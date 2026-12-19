"""Factual training blocks for additional cases with limited effective sample."""

import argparse
import hashlib
import time
import warnings
from pathlib import Path

import numpy as np

from oci.estimator_lab.adaptive import NAMES, candidates
from oci.estimator_lab.study import ENDPOINTS

from . import broad_factual
from .factual import moments
from .support_data import sample


def fingerprint():
    prior = Path(__file__).with_name("support_data.py")
    return hashlib.sha256(
        broad_factual.fingerprint().encode() + prior.read_bytes() + Path(__file__).read_bytes()
    ).hexdigest()


def simulate(j):
    ex = sample(j)
    s = ex.context
    bank = candidates(s)
    g, c = moments(bank, s, ex.assigned, ex.response)
    info = [
        ENDPOINTS.index(s.outcome),
        s.n,
        s.x.shape[1],
        s.embedded,
        s.a.mean(),
        ex.assigned.mean(),
        s.y.mean(),
        float(all(bank.support)),
    ]
    return {"index": j, "features": bank.features, "gram": g, "rhs": c, "info": info}


def run(a):
    if not 0 <= a.part < a.parts or min(a.count, a.batch) < 1:
        raise ValueError("invalid part or count")
    a.out.mkdir(exist_ok=True, parents=True)
    digest = fingerprint()
    start = time.monotonic()
    print("Support training", digest, flush=True)
    for j in range(a.part * a.batch, a.count, a.parts * a.batch):
        path = a.out / f"block_{j:06}.npz"
        indices = np.arange(j, min(j + a.batch, a.count))
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                if not np.array_equal(data["index"], indices) or str(data["digest"]) != digest:
                    raise ValueError("inconsistent block")
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            rows = [simulate(int(i)) for i in indices]
        data = {k: np.asarray([e[k] for e in rows]) for k in rows[0]}
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ValueError("nonfinite statistics")
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **data, digest=digest, names=np.array(NAMES))
        tmp.replace(path)
        print(j, len(rows), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=4)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--count", type=int, default=6144)
    p.add_argument("--out", type=Path, default=Path("lab/support"))
    run(p.parse_args())
