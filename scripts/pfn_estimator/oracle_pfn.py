"""Place frozen PFNs on the same symmetric interactions as the neural R-learner."""

import argparse
import csv
import fcntl
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.pfn_v5_pilot import disable_cudnn_attention

from .analyze import read, write
from .classical import measures
from .compare import ordered_jobs
from .evaluate import fingerprint
from .oracle_mlp import METHODS, PROBS, SIZES, STRENGTHS, block_data, exact
from .run import SEEDS, digest_file, model_for

BLOCKS = 32
NETWORKS = ("base", "bayes", "all")
CELLS = tuple((n, p) for n, p in SIZES if n <= 5000)


def paired_cases(root, block):
    """Create an ordinary binary RCT with the same sufficient statistic Z."""
    with (root / "oracle_mlp" / f"block_{block}.csv").open() as f:
        reference = {
            (int(r["n"]), int(r["p"]), float(r["d"])): r for r in csv.DictReader(f)
        }
    sign, u, raw, q = block_data(block)
    t = (
        np.random.default_rng([34567122, block])
        .integers(0, 2, len(raw))
        .astype(np.float32)
    )
    for n, p in CELLS:
        order = np.random.default_rng([88661139, block, p]).permutation(p)
        x = np.ascontiguousarray(raw[:n, order])
        new = np.ascontiguousarray(q[:, order])
        coords = np.sort(np.flatnonzero(order < 2))
        ij = np.triu_indices(p, 1)
        key = int(np.flatnonzero((ij[0] == coords[0]) & (ij[1] == coords[1]))[0])
        product = x[:, coords].prod(1)
        query = new[:, coords].prod(1).astype(float)
        np.testing.assert_array_equal(product, raw[:n, 0] * raw[:n, 1])
        np.testing.assert_array_equal(query, q[:, 0] * q[:, 1])
        observed = (np.concatenate([x, new]) + 1) / 2
        for amplitude in STRENGTHS:
            d = amplitude * sign
            z = (
                2 * (u[:n] < 0.5 + 0.5 * d * product.astype(float)).astype(np.float32)
                - 1
            )
            y = (1.0 + (2 * t[:n] - 1) * z) / 2
            np.testing.assert_array_equal((2 * y - 1) * (2 * t[:n] - 1), z)
            stats = exact(x, z, ij, key, d)
            ref = reference[n, p, amplitude]
            if int(ref["block"]) != block:
                raise ValueError("wrong block")
            for k, v in stats.items():
                np.testing.assert_allclose(v, float(ref[k]), rtol=0, atol=1e-12)
            target = d * query
            data = observed, t[:n], y, None, 0.5 - 0.5 * target, target, 1.0
            yield (
                {
                    "block": block,
                    "n": n,
                    "p": p,
                    "d": amplitude,
                    "sha": fingerprint(data),
                },
                data,
                coords,
            )


@torch.inference_mode()
def evaluate(net, data, coords):
    x, t, y, _, base, target, unit = data
    device = net.centers.device
    n = len(t)
    tr = torch.as_tensor(t, device=device)
    values = torch.as_tensor(x, device=device)
    label = torch.as_tensor(y, device=device)
    mask = torch.zeros_like(values)
    # Let the PFN tile attention internally so projected keys can be reused.
    logits, _, scale, memory = net(
        values[:n],
        tr,
        label,
        values[n:],
        M_ctx=mask[:n],
        M_q=mask[n:],
        outcome_type="binary",
    )
    arms = net.risk_stats(logits, scale)[0].cpu().double().numpy()
    stats = measures(arms, base, target, unit)
    # This diagnostic consults the identity only after fixing all predictions.
    i, j = coords.tolist()
    a, b = memory.cate_pair_a, memory.cate_pair_b
    match = ((a == i) & (b == j)) | ((a == j) & (b == i))
    stats.update(
        shortlisted=int(match.any()),
        gate=float(memory.g_ptau[match].max()) if match.any() else 0.0,
    )
    return stats


def run(root, device, seeds, variants):
    start = time.monotonic()
    for seed, name in ordered_jobs(seeds, variants):
        folder = root / str(seed) / name
        out = folder / "oracle_pair.jsonl"
        with (folder / ".oracle_pair.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if out.exists():
                continue
            path = folder / "research.pt"
            weights = digest_file(path)
            if (
                weights
                != json.loads((folder / "evaluation.json").read_text())["weights"]
            ):
                raise ValueError("weight identity changed")
            net = model_for(
                torch.load(path, weights_only=False, map_location="cpu"), name, device
            ).eval()
            tmp = out.with_suffix(".tmp")
            prev = []
            if tmp.exists():
                prev = [json.loads(v) for v in tmp.read_text().split("\n")[:-1]]
                tmp.write_text("".join(json.dumps(row) + "\n" for row in prev))
            code = digest_file(__file__)
            count = 0
            with tmp.open("a") as f:
                for b in range(BLOCKS):
                    for meta, data, coords in paired_cases(root, b):
                        expected = dict(
                            meta, script=code, weights=weights, seed=seed, variant=name
                        )
                        count += 1
                        if count <= len(prev):
                            if any(
                                prev[count - 1][k] != v for k, v in expected.items()
                            ):
                                raise ValueError("different recovery data")
                            continue
                        outrow = dict(expected, **evaluate(net, data, coords))
                        f.write(json.dumps(outrow, allow_nan=False) + "\n")
                    f.flush()
                    print(
                        seed,
                        name,
                        b,
                        count,
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            if count != BLOCKS * len(CELLS) * len(STRENGTHS) or len(prev) > count:
                raise ValueError("incomplete comparison")
            tmp.replace(out)
            del net


def summary(root, out, seeds, variants, *, scaled=False):
    import pandas as pd

    dataset = pd.concat(
        [pd.read_csv(root / "oracle_mlp" / f"block_{b}.csv") for b in range(BLOCKS)],
        ignore_index=True,
    )
    dataset = dataset[dataset.n <= 5000]
    keys = ["n", "p", "block", "d"]
    expected = dataset.sort_values(keys).set_index(keys)
    methods_cpu = list(METHODS)
    if scaled:
        records = [
            r
            for path in sorted((root / "scaled_transfer").glob("oracle_*_*.jsonl"))
            for r in read(path)
        ]
        scores = pd.DataFrame(records).set_index(keys).sort_index()
        if not scores.index.equals(expected.index):
            raise ValueError("incomplete scaled comparison")
        expected["scaled"] = scores.mse
        methods_cpu.append("scaled")
    draws = (
        np.random.default_rng(411944).multinomial(
            BLOCKS, np.full(BLOCKS, 1 / BLOCKS), size=5000
        )
        / BLOCKS
    )
    output = []
    details = []
    population = None
    runs = {}
    for name in variants:
        records = []
        for seed in seeds:
            folder = root / str(seed) / name
            df = (
                pd.DataFrame(read(folder / "oracle_pair.jsonl"))
                .set_index(keys)
                .sort_index()
            )
            if not df.index.equals(expected.index) or df.sha.nunique() != len(expected):
                raise ValueError("case grid changed")
            if (
                set(df.seed) != {seed}
                or set(df.variant) != {name}
                or set(df.weights)
                != {json.loads((folder / "evaluation.json").read_text())["weights"]}
            ):
                raise ValueError("changed fit")
            if population is None:
                population = df.sha
                if scaled and not scores.sha.equals(df.sha):
                    raise ValueError("different scaled cases")
            if not df.sha.equals(population):
                raise ValueError("unpaired scores")
            records.append(df)
        runs[name] = pd.concat(records).groupby(level=keys).mean(numeric_only=True)
    for n, p in CELLS:
        block = expected.xs((n, p), level=("n", "p"))
        methods = [*methods_cpu, *("pfn_" + name for name in variants)]
        if len(methods) != len(set(methods)):
            raise ValueError("duplicate method name")
        data = {k: block[k] for k in methods_cpu}
        for name in variants:
            cells = runs[name].xs((n, p), level=("n", "p"))
            data["pfn_" + name] = cells.mse
            for strength, g in cells.groupby(level="d"):
                details.append(
                    {
                        "n": n,
                        "p": p,
                        "d": strength,
                        "variant": name,
                        "shortlisted": g.shortlisted.mean(),
                        "mean_gate": g.gate.mean(),
                        "sd": 100 * np.sqrt(g.pvar.mean()),
                        "centered": 100 * np.sqrt(g.cmse.mean()),
                        "mean_rmse": 100
                        * np.sqrt(max(0.0, g.mse.mean() - g.cmse.mean())),
                        "arm_rmse": 100 * np.sqrt(g.arm.mean()),
                        "amplitude": g["cov"].mean() / g["var"].mean()
                        if strength
                        else None,
                    }
                )
        matrix = (
            pd.DataFrame(data)[methods].to_numpy().reshape(BLOCKS, len(STRENGTHS), -1)
        )
        if not np.isfinite(matrix).all() or (matrix < 0).any():
            raise ValueError("invalid losses")
        for k, d in enumerate([*STRENGTHS, "mixture"]):
            errors = PROBS @ matrix if d == "mixture" else matrix[:, k]
            rates = errors.mean(0)
            rmse = np.sqrt(rates) * 100
            boot = np.sqrt(draws @ errors) * 100
            for j, name in enumerate(methods):
                lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
                delta = boot[:, j] - boot[:, methods.index("raw")]
                lower, upper = np.quantile(delta, [0.025, 0.975])
                output.append(
                    {
                        "n": n,
                        "p": p,
                        "d": d,
                        "method": name,
                        "blocks": BLOCKS,
                        "rmse": rmse[j],
                        "gain": 100 * (1 - rates[j] / rates[0]) if rates[0] else None,
                        "lower": lo,
                        "upper": hi,
                        "vs_mlp": rmse[j] - rmse[methods.index("raw")],
                        "vs_mlp_lo": lower,
                        "vs_mlp_hi": upper,
                    }
                )
    write(out / "oracle_pair_summary.csv", output)
    write(out / "oracle_pair_diagnostics.csv", details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=["score", "summary"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--variants", choices=NETWORKS, nargs="+", default=NETWORKS)
    parser.add_argument("--scaled", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "score":
        disable_cudnn_attention()
        run(args.root, args.device, args.seeds, args.variants)
    else:
        summary(
            args.root,
            args.root / "analysis",
            args.seeds,
            args.variants,
            scaled=args.scaled,
        )
