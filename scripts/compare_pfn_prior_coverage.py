"""Compare realized distributions on matched training draws without reusing losses."""

import argparse
import json
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from oci.tabular_pfn.presets import get_preset
from oci.tabular_pfn.prior import PriorConfig, sample_tabular_study
from oci.tabular_pfn.unified_audit import realized_coverage

PRIOR = PriorConfig(**get_preset("SparseTabularCausalPFN")["prior"])


def measure(args):
    seed, n, path = args
    ep = sample_tabular_study(
        seed, n + 128, n_ctx=n, prior=replace(PRIOR, library_path=str(path))
    )
    m = ep["meta"]
    d = ep["true_ite"].astype(float) / m.get("noise_unit", 1.0)
    counts = realized_coverage(ep)
    return dict(
        seed=seed,
        n=n,
        p=m["p"],
        prior=path.stem,
        endpoint=m["outcome_type"],
        family=m.get("column_family", "factor"),
        structure=m["effect_structure"],
        randomized=m["randomized"],
        hidden=m["unmeasured"],
        heavy=m["heavy_missingness"],
        dense=m["dense"],
        needle=m["needle"],
        constant=m["is_constant_cate"],
        true_sd=d.std(),
        baseline_sd=m["signals"]["baseline"]["value"],
        effect_floor_missed=m["signals"]["effect"]["missed"],
        **counts,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--steps", type=int, default=5200)
    p.add_argument("--draws", type=int, default=12000)
    p.add_argument(
        "--priors",
        nargs="+",
        type=Path,
        default=[
            Path("benchmarks/prior_rounds/library") / f"unified_v{i}.json"
            for i in (4, 5)
        ],
    )
    args = p.parse_args()
    if not 0 < args.draws <= args.steps * 12:
        p.error("sample size must fit the requested training prefix")
    sizes = np.rint(
        np.exp(
            np.random.default_rng(42).uniform(
                np.log(80), np.log(20000), args.steps * 12
            )
        )
    ).astype(int)
    order = np.random.default_rng(1918).permutation(len(sizes))[: args.draws]
    jobs = (
        (4200000 + 2 * (12 + int(i)), int(sizes[i]), path)
        for i in order
        for path in args.priors
    )
    with Pool(args.workers) as pool:
        for record in pool.imap(measure, jobs, chunksize=6):
            print(json.dumps(record, default=lambda v: v.item(), allow_nan=False))


if __name__ == "__main__":
    main()
