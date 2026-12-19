"""Does changing only the embedding basis help the earlier explicit method?"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from oci.estimator_lab.basis import sources, whiten
from scripts.pfn_estimator import classical, representation


def run(part, parts, root):
    root.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for block in range(part, representation.BLOCKS, parts):
        out = root / f"{block}.jsonl"
        if out.exists():
            continue
        tmp = out.with_suffix(".tmp")
        with tmp.open("w") as f:
            for meta, data in representation.populations(block):
                x, t, y, _, mu, tau, unit = data
                if meta["coding"] != "distributed":
                    continue
                n = len(t)
                if meta["law"] == "null":
                    z = whiten(x[:, 1:], n)
                    z, k = sources(z, n)
                    z[:, k < -1.3] = np.sign(z[:, k < -1.3])
                    xx = np.column_stack([x[:, 0], z])
                raw, q = xx[:n], xx[n:]
                with warnings.catch_warnings(record=True) as msgs:
                    tr, yr, b = classical.residuals(raw, t, y, None, q)
                    r, v = classical.reference_matrices(raw, q, 10.0)
                    _, effect = classical.soft_effect(raw, q, r, v, tr[1], yr[1])
                    pred = classical.reconstruct("binary", b[1], effect)
                s = classical.measures(pred, mu, tau, unit)
                f.write(
                    json.dumps(
                        dict(
                            **meta,
                            **s,
                            issues=[str(m.message) for m in msgs],
                            binary=int(sum(k < -1.3)),
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
                if meta["law"] == representation.LAWS[-1]:
                    print(block, n, round(time.monotonic() - start, 1))
        tmp.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("lab/uncouple"))
    a = p.parse_args()
    run(a.part, a.parts, a.out)
