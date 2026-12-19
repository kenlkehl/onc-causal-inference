"""Combine an outcome-pretrained reader with a learned cohort representation."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from oci.estimator_lab.orient import rotate, whitening

from .history import DEVELOP


def split_axes(values, n, *, seed=4002):
    """Unsupervised orientation of the same subspace on context rows only."""
    if (
        values.ndim != 2
        or not np.isfinite(values).all()
        or n <= values.shape[1]
        or n >= len(values)
    ):
        raise ValueError("insufficient or invalid patient vectors")
    x = values.astype(float) - values[:n].mean(0, dtype=np.float64)
    v = x @ whitening(x[:n])
    rotation = rotate(v[:n], metric="logcosh", seed=seed, iterations=55)
    return v @ rotation


def variants(global_values, local_values, *, n, width=64):
    """Specify a compact shared representation and additional directed features."""
    if len(global_values) != len(local_values) or not 1 <= width <= local_values.shape[1]:
        raise ValueError("different patients or invalid width")
    a = global_values.astype(float)
    b = local_values[:, :width].astype(float)
    g = split_axes(a, n)
    v = split_axes(b, n)
    return {
        "learned_local": b,
        "learned_local_ica": v,
        "learned_joint": np.column_stack([a, b]),
        "learned_joint_ica": np.column_stack([g, v]),
    }


def run(a):
    for group in a.groups:
        folder = a.out / group
        folder.mkdir(exist_ok=True, parents=True)
        for i in a.indices:
            file = DEVELOP[i] + ".npz"
            path = folder / file
            with np.load(a.shared / group / file) as h, np.load(a.local / group / file) as k:
                np.testing.assert_array_equal(h["rows"], k["rows"])
                if str(h["group"]) != group or str(k["group"]) != group:
                    raise ValueError("unmatched text")
                version = hashlib.sha256(
                    Path(__file__).read_bytes()
                    + (str(h["model"]) + str(k["model"]) + str(a.width)).encode()
                ).hexdigest()
                if path.exists():
                    with np.load(path) as cached:
                        np.testing.assert_array_equal(cached["rows"], k["rows"])
                        if str(cached["model"]) != version:
                            raise ValueError("different fit")
                    continue
                values = variants(
                    h["learned_response"], k["learned_components"], n=4096, width=a.width
                )
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, group=group, rows=k["rows"], model=version, **values)
                tmp.replace(path)
                print(
                    i,
                    group,
                    values["learned_joint"].shape,
                    values["learned_joint_ica"].shape,
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("shared", type=Path)
    p.add_argument("local", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--width", type=int, default=64)
    p.add_argument(
        "--groups", nargs="+", choices=["develop", "indirect"], default=["develop", "indirect"]
    )
    run(p.parse_args())
