"""Post-prediction diagnostic for the six public studies with histories."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .open_studies import source
from .public_inputs import load
from .score_information import explained, gram_matrix


def run(a):
    suite = source(a.source)
    original = pd.read_csv(a.scores)
    rows = []
    # All labels are available here only after the treatment comparison.
    completed = original[original.method == "all"]
    if len(completed) != 37:
        raise ValueError("need completed public predictions")
    for i in range(29, 35):
        data, groups, h = load(a.data / f"public_{i}.npz", a.frozen)
        slots = {
            "all": groups >= 0,
            "notes": (groups > 0) & (groups < 4),
            "series": groups == 4,
            "table": groups == 0,
        }
        observed, truth = suite.build_tier1_study(suite.get_tier1_specs("full_dev")[i])
        if observed.input_digest() != h:
            raise ValueError("changed evaluator")
        base = completed.loc[completed["index"] == i].iloc[0]
        if base.study != truth.study_id:
            raise ValueError("different public profile")
        for name, ix in slots.items():
            if not ix.any():
                continue
            out = original[
                (original["index"] == i) & (original.method == ("x" if name == "table" else name))
            ].iloc[0]
            kernel = gram_matrix(data.x[:, ix], data.query[:, ix])
            for k, y in (("c", truth.mu0_q), ("t", truth.mu1_q), ("d", truth.cate_q)):
                stats = explained(kernel, y / base.unit)
                var = out[k + "var"]
                np.testing.assert_allclose(
                    var, stats["variation"] * (len(y) - 1) / len(y), atol=1.0e-6
                )
                rows.append(
                    dict(
                        study=truth.study_id,
                        ot=base.ot,
                        index=i,
                        view=name,
                        p=int(ix.sum()),
                        target=k,
                        gain=1 - out[k + "cmse"] / var,
                        cor=out[k + "cov"] / np.sqrt(max(1.0e-20, var * out[k + "pvar"])),
                        **stats,
                    )
                )
        print(i, flush=True)
    pd.DataFrame(rows).to_csv(a.out, mode="x", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--frozen", required=True)
    p.add_argument("--data", type=Path, default=Path("lab/factual_public"))
    p.add_argument("--source", type=Path, default=Path("lab/other/benchmarks"))
    p.add_argument("--scores", type=Path, default=Path("lab/other/results/moments.csv"))
    p.add_argument("--out", type=Path, default=Path("lab/other/results/information.csv"))
    run(p.parse_args())
