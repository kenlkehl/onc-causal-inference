"""Do delayed or incomplete charts still carry the same patient measurements?

A supervised diagnostic outside the treatment estimator. Regressions use
historical-patient measurements for scoring only. No fitted model is saved.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import clean_panel, reader_panel, visibility
from .history import DEVELOP


def schemes(x, n):
    original = x["full"]
    if (
        set(x) != set(visibility.MODES)
        or not (1 <= n < len(original))
        or not np.isfinite(original).all()
    ):
        raise ValueError("incorrect measurement views")
    views = {"full": original}
    for mode in visibility.SCENARIOS:
        partial = x[mode]
        if (
            partial.shape != original.shape
            or np.isinf(partial).any()
            or (np.isnan(partial).any(1) != np.isnan(partial).all(1)).any()
        ):
            raise ValueError("missing or incomplete representation")
        views[mode] = partial
        views[mode + "_shift"] = np.vstack([original[:n], partial[n:]])
    return views


def run(a):
    features = []
    interactions = []
    sizes = []
    for i, key in enumerate(DEVELOP):
        name = key + ".npz"
        with np.load(a.clean / name, allow_pickle=False) as f:
            rows = f["rows"]
        raw, labels, _ = clean_panel.inputs(i, folder=a.clean, root=a.root)
        data, counts = visibility.read(a.features / name, visibility.files(a, i), rows)
        for mode, c in counts.items():
            for split, z in (
                ("train", c[: clean_panel.N]),
                ("query", c[clean_panel.N :]),
            ):
                sizes.append(
                    {
                        "cohort": key,
                        "view": mode,
                        "split": split,
                        "patients": len(z),
                        "missing": (z == 0).sum(),
                        "notes": z.sum(),
                    }
                )
        for view, measurements, terms in reader_panel.probe(
            i, raw, labels, schemes(data, clean_panel.N)
        ):
            features.extend([{**r, "view": view} for r in measurements])
            interactions.extend([{"cohort": key, "view": view, **r} for r in terms])
        print(key, flush=True)
    a.report.mkdir(parents=True, exist_ok=True)
    for rows, filename in (
        (features, "features"),
        (interactions, "terms"),
        (sizes, "counts"),
    ):
        pd.DataFrame(rows).to_csv(a.report / (filename + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    visibility.paths(p)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--features", type=Path, default=Path("lab/reader_work/visible"))
    p.add_argument("report", type=Path)
    run(p.parse_args())
