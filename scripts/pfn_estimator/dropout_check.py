"""A paired sensitivity check of hidden-layer dropout, with identical batch orders."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from . import mlp
from . import mlp_optimization as opt
from .analyze import write


def bypass(layer, inputs, output):
    """Consume the same RNG draws as usual, but return the unmasked input."""
    if layer.training != torch.is_grad_enabled():
        raise RuntimeError("dropout mode does not match the current fitting phase")
    if not layer.training and not torch.equal(output, inputs[0]):
        raise RuntimeError("evaluation applied a dropout mask")
    return inputs[0]


def unmasked(p, d, seed, original=mlp.model):
    net = original(p, d, seed)
    layers = [l for l in net.modules() if isinstance(l, nn.Dropout)]
    if len(layers) != 2 or any(l.p != 0.2 or l.inplace for l in layers):
        raise ValueError("unexpected hidden layers")
    for layer in layers:
        layer.register_forward_hook(bypass)
    return net


def run(root, part, parts):
    target = root / "unmasked"
    folder = target / "optimization"
    folder.mkdir(exist_ok=True, parents=True)
    rates = (root / "optimization" / "chosen.json").read_text()
    if json.loads(rates) != {"dense": 0.25, "scaled": 0.03}:
        raise ValueError("unexpected optimization rates")
    dest = folder / "chosen.json"
    temp = folder / f"chosen_{part}.tmp"
    temp.write_text(rates)
    temp.replace(dest)
    with patch.object(mlp, "model", unmasked):
        opt.run(target, part, parts, "replicate")


def summarize(root):
    fields = ["law", "arch", "seed"]
    regular = (
        opt.frame(root / "optimization", "replicate").set_index(fields).sort_index()
    )
    unmasked = (
        opt.frame(root / "unmasked" / "optimization", "replicate")
        .set_index(fields)
        .sort_index()
    )
    if not regular[["sha", "lr"]].equals(unmasked[["sha", "lr"]]):
        raise ValueError("unmatched cases or rates")
    n = len(opt.REPLICATION)
    weights = (
        np.random.default_rng(672391).multinomial(n, np.full(n, 1 / n), size=5000) / n
    )
    rows = []
    for (law, arch), g in regular.groupby(level=[0, 1]):
        other = unmasked.loc[g.index]

        diff = 100 * (
            np.sqrt(weights @ other.mse.to_numpy())
            - np.sqrt(weights @ g.mse.to_numpy())
        )
        lo, hi = np.quantile(diff, [0.025, 0.975])
        rmse = 100 * np.sqrt(g.mse.mean())
        new = 100 * np.sqrt(other.mse.mean())
        rows.append(
            {
                "law": law,
                "arch": arch,
                "blocks": n,
                "dropout": rmse,
                "no_dropout": new,
                "difference": new - rmse,
                "lo": lo,
                "hi": hi,
                "bias": 100 * (other.pate - other.ate).mean(),
                "prop_rmse": 100 * np.sqrt(other.prop.mean()),
                "outcome_rmse": 100 * np.sqrt(other.outcome.mean()),
                "within": 100 * np.sqrt(other.cmse.mean()),
                "gain": 100 * (1 - other.cmse.mean() / other["var"].mean())
                if other["var"].mean()
                else None,
            }
        )
    write(root / "optimization" / "dropout.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("part", nargs="?", type=int, default=0)
    parser.add_argument("--parts", type=int, default=3)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("part out of range")
    torch.set_num_threads(1)
    if args.summary:
        summarize(args.root)
    else:
        run(args.root, args.part, args.parts)
