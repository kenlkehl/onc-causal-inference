"""Does a word factorization add information to the note reader in real templates?"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.incidence import Incidence, _texts, vocabulary

from .clean_inputs import read
from .clean_panel import N, inputs, probes
from .coverage import remove_summary
from .history import DEVELOP
from .text_inputs import read_records


def run(a):
    start = time.monotonic()
    ids = json.loads((a.root / "train" / "patient_ids.json").read_text())
    results = []
    for i, key in enumerate(DEVELOP):
        rows, _ = read(a.clean, key)
        histories = {j: remove_summary(z) for j, z in read_records(a.corpus, key, ids, rows)}
        patients = [histories[j] for j in rows]
        vocab, x, ok = vocabulary(patients[:N])
        if not ok.all():
            raise ValueError("missing histories")
        xq = vocab.transform(list(_texts(patients[N:])))
        features = {}
        for name in ("pca", "sparse", "categorical"):
            method = Incidence.fit(x, method=name)
            col = np.vstack([method.transform(x), method.transform(xq)])
            print(key, name, col.shape, round(time.monotonic() - start, 2), flush=True)
            features[name] = col if col.shape[1] else np.zeros((len(patients), 1))
        # Evaluate with the same readout and measurement labels as the
        # preceding reader comparison. None of these labels are training inputs.
        y, names, base = inputs(i, folder=a.clean, root=a.root)
        fixed = "large+pairs+visits"
        views = [fixed, *features, *[fixed + "+" + v for v in features]]
        results.extend(probes(i, y, names, {**base, **features}, views))
    df = pd.DataFrame(results)
    df.to_csv(a.out, mode="x", index=False)
    print(df.groupby(["view", "generic"]).r2.mean().unstack().round(3))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--clean", type=Path, default=Path("lab/clean"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    run(p.parse_args())
