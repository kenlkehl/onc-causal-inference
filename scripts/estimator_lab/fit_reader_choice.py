"""Fit reader weights from per-patient randomized observations only.

This module has no access path for simulation laws, true effects, patient
histories, study identifiers, query labels or earlier performance measures.
Only one outcome in each randomized assignment enters each fitted model.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from oci.representation_lab import reader_weights as model

DRAWS = 12
PILOT = 192
SITES = 6
FIELDS = {"assignment", "observed", "forecasts", "scale"}


def checksum(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write(dest, data):
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(dest)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def libraries():
    return {path.name: digest(path) for path in (Path(__file__), Path(model.__file__))}


def check(folder, stamp):
    info = json.loads((folder / "inputs.json").read_text())
    if (
        not stamp
        or info["version"] != stamp
        or info["fit"] != libraries()
        or len(info["sites"]) != SITES
    ):
        raise ValueError("different pilot definition")
    return info["sites"]


def site_moments(path, mark):
    if digest(path) != mark:
        raise ValueError("pilot changed")
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != FIELDS or len(data.files) != len(FIELDS):
            raise ValueError("only factual pilot inputs are permitted")
        p = data["forecasts"]
        a = data["assignment"]
        y = data["observed"]
        scale = data["scale"]
    n = len(scale)
    if (
        n < 1
        or p.shape != (n, PILOT, 2, model.K)
        or a.shape != (n, DRAWS, PILOT)
        or y.shape != a.shape
        or scale.shape != (n,)
    ):
        raise ValueError("malformed pilot records")
    rows = [
        model.average(
            model.pilot_loss(p[i], a[i, k], y[i, k], scale[i]) for i in range(n)
        )
        for k in range(DRAWS)
    ]
    print(path.name, n, flush=True)
    return rows


def excluding(blocks, site):
    """Each element corresponds to one cancer, never one individual row."""
    if not 0 <= site < len(blocks) or len(blocks) < 3:
        raise ValueError("missing training population")
    seen = [loss for j, loss in enumerate(blocks) if j != site]
    return {
        "fixed": model.fixed(seen),
        "learned": model.solve(seen),
        "robust": model.solve(seen, robust=True),
    }


def fit(folder, stamp):
    signatures = check(folder, stamp)
    library = [site_moments(folder / f"{i}.npz", h) for i, h in enumerate(signatures)]
    records = []
    for k in range(DRAWS):
        blocks = [source[k] for source in library]
        for i in range(len(library)):
            fits = excluding(blocks, i)
            for name, sol in fits.items():
                records.append(
                    {
                        "held": i,
                        "draw": k,
                        "method": name,
                        "values": sol.weights.tolist(),
                        "loss": sol.worst,
                        "gap": sol.gap,
                    }
                )
    dest = folder / "mixtures.json"
    block = {
        "version": stamp,
        "inputs": signatures,
        "records": records,
        "hash": checksum(records),
    }
    if dest.exists() and json.loads(dest.read_text()) != block:
        raise ValueError("different pilot fits")
    write(dest, block)
    print("fits", len(records), block["hash"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--frozen", required=True)
    args = p.parse_args()
    fit(args.folder, args.frozen)
