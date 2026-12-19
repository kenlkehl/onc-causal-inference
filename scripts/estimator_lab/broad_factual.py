"""Create restartable training blocks from independent randomized observations."""

import argparse
import hashlib
import time
import warnings
from pathlib import Path

import numpy as np

from oci.estimator_lab.adaptive import NAMES, candidates
from oci.estimator_lab.study import ENDPOINTS

from . import factual
from .broad_data import generate


def simulate(i):
    episode = generate(i)
    s = episode.context
    pred = candidates(s)
    gram, rhs = factual.moments(pred, s, episode.assigned, episode.response)
    return {
        "features": pred.features,
        "gram": gram,
        "rhs": rhs,
        "index": i,
        "info": [
            ENDPOINTS.index(s.outcome),
            s.n,
            s.x.shape[1],
            s.embedded,
            s.a.mean(),
            episode.assigned.mean(),
            s.y.mean(),
            float(all(pred.support)),
        ],
    }


def fingerprint():
    root = Path(__file__).resolve().parents[2]
    files = [Path(__file__), Path(__file__).with_name("broad_data.py")]
    for name in ("censor", "interaction", "adjustment", "adaptive", "packed", "signs"):
        files.append(root / "oci" / "estimator_lab" / (name + ".py"))
    h = hashlib.sha256(factual.fingerprint().encode())
    for file in files:
        h.update(file.read_bytes())
    return h.hexdigest()


def run(out, part, parts, count, batch):
    if not 0 <= part < parts or min(count, batch) < 1:
        raise ValueError("invalid training block configuration")
    out.mkdir(exist_ok=True, parents=True)
    sha = fingerprint()
    start = time.monotonic()
    print("Training statistics", sha, flush=True)
    for i in range(part * batch, count, parts * batch):
        path = out / f"block_{i:06}.npz"
        ix = np.arange(i, min(i + batch, count))
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                if not np.array_equal(data["index"], ix) or str(data["digest"]) != sha:
                    raise ValueError("training configuration changed")
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            rows = [simulate(int(j)) for j in ix]
        data = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ValueError("invalid statistics")
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **data, digest=sha, names=np.array(NAMES))
        tmp.replace(path)
        print(i, len(rows), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=8)
    p.add_argument("--count", type=int, default=16384)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("lab/broad"))
    a = p.parse_args()
    run(a.out, a.part, a.parts, a.count, a.batch)
