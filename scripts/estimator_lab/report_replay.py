"""Change only how repeated phrases are grouped in a full chart comparison.
Use the identical neural, lexical and visit features and context vocabulary.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.phrase_groups import alternatives
from oci.estimator_lab.shared_language import conditioned

from .mixed_inputs import N
from .reports_local import observed


def run(a):
    start = time.monotonic()
    a.out.mkdir(exist_ok=True, parents=True)
    for i in a.indices:
        path = a.out / f"input_{i}.npz"
        if path.exists():
            raise FileExistsError(path)
        with np.load(a.source / path.name) as f:
            old = {k: f[k] for k in f.files}
        with np.load(a.raw / path.name) as f:
            if not np.array_equal(old["rows"], f["rows"]):
                raise ValueError("patients changed")
        x, _ = observed(i, a.raw)
        if not a.skip_replay:
            original, _ = conditioned(x[:N], estimator="pool")
            np.testing.assert_allclose(old["phrases"], original.transform(x), atol=1.0e-8)
        keep = alternatives(x[:N])
        sx = x[:, keep]
        model, _ = conditioned(sx[:N], estimator="pool")
        old["phrases"] = model.transform(sx)
        tmp = path.with_suffix(".tmp")
        with tmp.open("xb") as f:
            np.savez_compressed(f, **old)
        tmp.replace(path)
        print(
            i,
            x.shape[1],
            keep.sum(),
            old["phrases"].shape[1],
            round(time.monotonic() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--source", type=Path, default=Path("lab/report_whole"))
    p.add_argument("--raw", type=Path, default=Path("lab/report_inventory"))
    p.add_argument("--out", type=Path, default=Path("lab/alternatives/report_whole"))
    p.add_argument("--skip-replay", action="store_true")
    run(p.parse_args())
