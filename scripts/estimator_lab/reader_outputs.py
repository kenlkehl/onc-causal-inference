"""Checksummed forecasts for future audit of the synthetic reader comparison.

One immutable, query-only forecast per fitted method in the experiment. Do
not store inputs, patient labels, oracle surfaces or simulated parameters.
"""

import numpy as np

from .confirm_models import digest


def name_for(path, name):
    if not name.isidentifier():
        raise ValueError("invalid method")
    return path.with_suffix("") / (name + ".npz")


def save(path, name, predictions, n):
    dst = name_for(path, name)
    if (
        "reference" not in predictions
        or any(not k.isidentifier() for k in predictions)
        or any(
            v.shape != (n, 2) or v.dtype.kind != "f" or not np.isfinite(v).all()
            for v in predictions.values()
        )
    ):
        raise ValueError("expected a complete set of query forecasts")
    dst.parent.mkdir(parents=True, exist_ok=True)
    temp = dst.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez(f, **predictions)
    temp.replace(dst)
    return digest(dst)


def verify(path, scores, archives):
    if set(scores) != set(archives):
        raise ValueError("mismatch in saved forecast list")
    for name, sig in archives.items():
        file = name_for(path, name)
        if not file.is_file() or digest(file) != sig:
            raise ValueError("missing or changed forecast")


def read(path, name, checksum, n, methods):
    file = name_for(path, name)
    if digest(file) != checksum:
        raise ValueError("changed forecast")
    with np.load(file, allow_pickle=False) as f:
        if set(f.files) != set(methods) or len(f.files) != len(methods):
            raise ValueError("different forecasts")
        values = {k: f[k] for k in f.files}
    for x in values.values():
        if x.shape != (n, 2) or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError("invalid query predictions")
    return values
