"""Post-hoc stability checks on a fixed evaluator, without refitting an estimator."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .open_studies import source
from .public_inputs import load
from .score_information import explained, gram_matrix


def diagnostics(x, q, y, seed, *, blocks=10, permutations=20):
    """Delete one block of new patients. Leave the context and encoder fixed."""
    rng = np.random.default_rng(seed)
    groups = rng.permutation(len(y)) % blocks
    matrix = gram_matrix(x, q)
    actual = explained(matrix, y)
    pieces = []
    for i in range(blocks):
        keep = np.flatnonzero(groups != i)
        pieces.append(explained(matrix[np.ix_(keep, keep)], y[keep])["fraction"])
    shuffled = [explained(matrix, rng.permutation(y))["fraction"] for _ in range(permutations)]
    return {
        "gain": actual["fraction"],
        "jack_se": np.std(pieces) * np.sqrt(blocks - 1),
        "shuffle_mean": np.mean(shuffled),
        "shuffle_sd": np.std(shuffled, ddof=1),
        "ridge_002": explained(gram_matrix(x, q, 0.02), y)["fraction"],
        "ridge_050": explained(gram_matrix(x, q, 0.50), y)["fraction"],
    }


def run(a):
    suite = source(a.source)
    scored = pd.read_csv(a.results / "information.csv")
    out = []
    for i in range(29, 35):
        data, _, h = load(a.data / f"public_{i}.npz", a.frozen)
        obs, truth = suite.build_tier1_study(suite.get_tier1_specs("full_dev")[i])
        if h != obs.input_digest():
            raise ValueError("changed generator")
        result = diagnostics(data.x, data.query, truth.cate_q, seed=671827 + i)
        base = scored.query("index == @i and view=='all' and target=='d'")
        if len(base) != 1 or base.study.iloc[0] != truth.study_id:
            raise ValueError("unknown case")
        np.testing.assert_allclose(result["gain"], base.fraction.iloc[0], atol=1.0e-7)
        print(i, result, flush=True)
        out.append({"study": truth.study_id, "index": i, **result})
    pd.DataFrame(out).to_csv(a.results / "sensitivity.csv", index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--frozen", required=True)
    p.add_argument("--data", type=Path, default=Path("lab/factual_public"))
    p.add_argument("--source", type=Path, default=Path("lab/other/benchmarks"))
    p.add_argument("--results", type=Path, default=Path("lab/other/results"))
    run(p.parse_args())
