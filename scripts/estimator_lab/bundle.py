"""Pack local inference weights and numerical normalization, without patient data."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from oci.estimator_lab.api import Estimator


def pack(
    out, regression, encoders=(), orientation=None, background=None, local_width=0, visit_groups=0
):
    if (
        bool(encoders) != bool(orientation)
        or bool(background) != bool(local_width)
        or ((local_width or visit_groups) and not encoders)
        or min(local_width, visit_groups) < 0
    ):
        raise ValueError("supply matching text artifacts")
    out.mkdir(exist_ok=False, parents=True)
    digests = {}

    def add(source, name):
        target = out / name
        shutil.copyfile(source, target)
        with target.open("rb") as f:
            digests[name] = hashlib.file_digest(f, "sha256").hexdigest()
        return name

    spec = {"version": 1, "regression": add(regression, "regression.npz"), "sha256": digests}
    if encoders:
        reader = {
            "encoders": [add(v, f"text_{i}.pt") for i, v in enumerate(encoders)],
            "orientation": add(orientation, "directions.npz"),
            "local_width": local_width,
            "visit_groups": visit_groups,
        }
        if local_width:
            reader["background"] = add(background, "reference.npz")
        spec["reader"] = reader
    (out / "model.json").write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    return Estimator.load(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("regression", type=Path)
    p.add_argument("--encoders", type=Path, nargs="+", default=[])
    p.add_argument("--orientation", type=Path)
    p.add_argument("--background", type=Path)
    p.add_argument("--local-width", type=int, default=0)
    p.add_argument("--visit-groups", type=int, default=0)
    a = p.parse_args()
    print(pack(**vars(a)).model["format"])
