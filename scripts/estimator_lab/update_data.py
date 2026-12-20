"""Frozen extra simulations for patient-specific combinations.

A context expert never sees a new patient's randomized assignment or outcome.
These two observations are used only to compute a single training residual.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab import adaptive, network
from oci.representation_lab import patient_update as update

from . import broad_data, training_data
from .confirm_models import digest
from .extra_panel import put
from .reader_eval import checksum
from .transport_eval import PROJECTION

START = 39_017_861
COUNT = 8192
QUERY = 768
BLOCK = 8


def metadata(a):
    modules = [
        Path(__file__),
        Path(broad_data.__file__),
        Path(training_data.__file__),
        Path(update.__file__),
        *sorted(Path(network.__file__).parent.glob("*.py")),
    ]
    if digest(a.model) != PROJECTION:
        raise ValueError("mismatched treatment model")
    return {
        "start": START,
        "count": a.count,
        "query": a.query,
        "block": BLOCK,
        "projection": PROJECTION,
        "methods": list(adaptive.NAMES),
        "code": {"/".join(k.parts[-3:]): digest(k) for k in modules},
    }


def simulate(i, query, base):
    item = broad_data.generate(START + i, query=query)
    study = item.context
    bank = adaptive.candidates(study)
    if not all(bank.support):
        if study.outcome != "rmst":
            raise ValueError("unexpected support failure")
        return None
    data = update.encode(study, bank, base)
    r = update.one_observation(data, item.assigned, item.response)
    return {**data.arrays(), "residual": r, "assigned": item.assigned}


def shapes(n):
    return {
        "stats": (update.CONTEXT,),
        "dev": (n, 2, update.METHODS),
        "base": (n, 2),
        "bounded": (),
        "assigned": (n,),
        "residual": (n,),
    }


def read(path, key, first, query):
    with np.load(path, allow_pickle=False) as f:
        if str(f["metadata"]) != key:
            raise ValueError("different frozen context model")
        ids = f["index"]
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or np.any(np.diff(ids) <= 0)
            or np.any(ids < first)
            or np.any(ids >= first + BLOCK)
        ):
            raise ValueError("different factual training block")
        expected = shapes(query)
        if set(f.files) != set(expected) | {"metadata", "index"}:
            raise ValueError("unexpected field in training data")
        arr = {k: f[k] for k in expected}
    for k, x in arr.items():
        if x.shape != (len(ids), *expected[k]) or not np.isfinite(x).all():
            raise ValueError("invalid study matrix")
    if not np.isin(arr["assigned"], (0, 1)).all() or arr["bounded"].dtype != np.bool_:
        raise ValueError("invalid allocation or endpoint type")
    return ids, arr


def block(path, base, stamp, first, query):
    if not path.is_file():
        result = {}
        for j in range(first, first + BLOCK):
            row = simulate(j, query, base)
            if row is not None:
                result[j] = row
        values = {}
        for k, shape in shapes(query).items():
            dtype = np.bool_ if k == "bounded" else np.float32
            values[k] = np.asarray(
                [x[k] for x in result.values()], dtype=dtype
            ).reshape(len(result), *shape)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(
                f,
                index=np.array(list(result), dtype=np.int64),
                metadata=stamp,
                **values,
            )
        read(tmp, stamp, first, query)
        tmp.replace(path)
    return len(read(path, stamp, first, query)[0])


def manifest(out):
    return json.loads((out / "protocol.json").read_text())


def load(out, key, count=None):
    info = manifest(out)
    if checksum(info) != key:
        raise ValueError("changed historical panel")
    if count is None:
        count = info["count"]
    if count > info["count"] or count < 1 or count % BLOCK:
        raise ValueError("invalid number of training designs")
    matched = 0
    ids = np.empty(count, dtype=np.int64)
    data = {}
    for i in range(0, count, BLOCK):
        indices, b = read(out / f"batch_{i:05d}.npz", key, i, info["query"])
        use = slice(matched, matched + len(indices))
        for k, x in b.items():
            if k not in data:
                data[k] = np.empty((count, *x.shape[1:]), dtype=x.dtype)
            data[k][use] = x
        ids[use] = indices
        matched += len(indices)
    if matched == 0:
        raise ValueError("no supported studies")
    return ids[:matched], {k: v[:matched] for k, v in data.items()}


def run(a):
    start = time.perf_counter()
    if a.count < 1 or a.count % BLOCK or a.query < 4:
        raise ValueError("invalid study sample")
    spec = metadata(a)
    key = checksum(spec)
    if not a.frozen:
        a.out.mkdir(exist_ok=True, parents=True)
        path = a.out / "protocol.json"
        if path.exists() and manifest(a.out) != spec:
            raise ValueError("other historical study")
        if not path.exists():
            put(path, spec)
        print(key, flush=True)
        return
    if key != a.frozen or spec != manifest(a.out):
        raise ValueError("wrong simulation or model")
    base = network.load(a.model)
    stop = a.end or a.count
    if (
        not 0 <= a.part < a.parts
        or not 0 <= a.begin < stop <= a.count
        or a.begin % BLOCK
        or stop % BLOCK
    ):
        raise ValueError("invalid block assignment")
    for first in range(a.begin + BLOCK * a.part, stop, BLOCK * a.parts):
        n = block(a.out / f"batch_{first:05d}.npz", base, key, first, a.query)
        print(first, n, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--count", type=int, default=COUNT)
    p.add_argument("--query", type=int, default=QUERY)
    p.add_argument("--frozen")
    p.add_argument("--begin", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    run(p.parse_args())
