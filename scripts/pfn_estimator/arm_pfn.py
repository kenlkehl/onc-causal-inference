"""Score the frozen PFNs on the 48 population replications of the arm experiment."""

import argparse
import fcntl
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.pfn_v5_pilot import disable_cudnn_attention

from . import arm_evidence as ae
from .analyze import read, write
from .compare import ordered_jobs
from .evaluate import report_case
from .run import SEEDS, digest_file, model_for

MODELS = ("base", "bayes", "all")
BLOCKS = ae.SEEDS[12:]


def cases(root):
    for block in BLOCKS:
        ref = read(root / "arm_evidence" / f"seed_{block}.jsonl")
        for law, data in ae.families(block):
            [key] = {r["sha"] for r in ref if r["law"] == law}
            yield (
                {"panel": "arm_placement", "ot": "binary", "seed": block, "law": law},
                data,
                key,
            )


def run(root, seeds, variants, device):
    for seed, name in ordered_jobs(seeds, variants):
        start = time.monotonic()
        folder = root / str(seed) / name
        out = folder / "arm_placement.jsonl"
        with (folder / ".arm_placement.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if out.exists():
                continue
            path = folder / "research.pt"
            sha = digest_file(path)
            if sha != json.loads((folder / "evaluation.json").read_text())["weights"]:
                raise ValueError("changed weights")
            net = model_for(
                torch.load(path, map_location="cpu", weights_only=False), name, device
            ).eval()
            tmp = out.with_suffix(".tmp")
            with tmp.open("w") as f:
                for i, (meta, data, key) in enumerate(cases(root), 1):
                    row = report_case(net, meta, data)
                    if row["sha"] != key:
                        raise ValueError("different synthetic patients")
                    row.update(variant=name, train=seed, weights=sha)
                    f.write(
                        json.dumps(row, default=lambda x: x.item(), allow_nan=False)
                        + "\n"
                    )
                    if i % 32 == 0:
                        print(
                            seed,
                            name,
                            i,
                            round(time.monotonic() - start, 1),
                            flush=True,
                        )
            if i != len(BLOCKS) * 8:
                raise ValueError("incomplete cases")
            tmp.replace(out)
            del net


def comparison(root):
    import pandas as pd

    directory = root / "arm_evidence"
    tab = pd.DataFrame(
        [row for b in BLOCKS for row in read(directory / f"seed_{b}.jsonl")]
    )
    grid = {
        name: tab[tab.rule == name].set_index(["law", "seed"]).sort_index()
        for name in ae.RULES
    }
    for v in MODELS:
        for s in SEEDS:
            path = root / str(s) / v
            data = (
                pd.DataFrame(read(path / "arm_placement.jsonl"))
                .set_index(["law", "seed"])
                .sort_index()
            )
            sha = json.loads((path / "evaluation.json").read_text())["weights"]
            if not (
                (data.train == s) & (data.variant == v) & (data.weights == sha)
            ).all():
                raise ValueError("unmatched model")
            grid[f"{v}_{s}"] = data
    ref = grid["original"]
    if len(ref) != 8 * len(BLOCKS) or ref.index.has_duplicates:
        raise ValueError("wrong size reference")
    for data in grid.values():
        if not data.sha.equals(ref.sha):
            raise ValueError("unpaired predictions")
        np.testing.assert_allclose(data[["var", "ate"]], ref[["var", "ate"]])
        np.testing.assert_allclose(
            data.mse, data.cmse + (data.pate - data.ate) ** 2, atol=1.0e-12
        )
    n = len(BLOCKS)
    w = np.random.default_rng(95581).multinomial(n, np.full(n, 1 / n), size=5000) / n
    values = []
    methods = (*ae.RULES, *MODELS)
    for law in ref.index.levels[0]:
        cases = {key: data.loc[law] for key, data in grid.items()}
        for candidate in methods:
            fits = (
                [candidate]
                if candidate in ae.RULES
                else [f"{candidate}_{s}" for s in SEEDS]
            )
            g = [cases[k] for k in fits]

            def scores(rows):
                return np.stack([a.mse.values for a in rows]).mean(0)

            def interval(y, x):
                return np.quantile(
                    100 * (np.sqrt(w @ y) - np.sqrt(w @ x)), [0.025, 0.975]
                )

            mse = scores(g)
            row = {
                "law": law,
                "method": candidate,
                "n": n,
                "rmse": 100 * np.sqrt(mse.mean()),
                "mean_rmse": 100 * np.sqrt(np.mean([(a.pate - a.ate) ** 2 for a in g])),
                "within": 100 * np.sqrt(np.mean([a.cmse for a in g])),
                "bias": 100 * np.mean([a.pate - a.ate for a in g]),
            }
            for k in ["arms", "symmetric_mix"]:
                row[k + "_lo"], row[k + "_hi"] = interval(mse, cases[k].mse.values)
            if law == "symmetric":
                other = scores([grid[k].loc["treated"] for k in fits])
                row["vs_treated"] = 100 * (np.sqrt(mse.mean()) - np.sqrt(other.mean()))
                row["change_lo"], row["change_hi"] = interval(mse, other)
            else:
                row.update(vs_treated=None, change_lo=None, change_hi=None)
            for i, s in enumerate(SEEDS):
                row["rmse_" + str(s)] = (
                    100 * np.sqrt(g[i].mse.mean()) if candidate in MODELS else None
                )
            values.append(row)
    write(directory / "matched.csv", values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=["score", "summary"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--variants", choices=MODELS, nargs="+", default=MODELS)
    args = p.parse_args()
    if args.action == "score":
        torch.set_num_threads(1)
        disable_cudnn_attention()
        run(args.root, args.seeds, args.variants, args.device)
    else:
        comparison(args.root)
