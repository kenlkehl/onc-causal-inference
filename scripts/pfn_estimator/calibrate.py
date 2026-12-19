"""Calibrate fixed pure MSE multipliers using disjoint studies at the parent fit."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from oci.tabular_pfn.model import SparseTabularCausalPFN
from scripts.pfn_v5_pilot import disable_cudnn_attention, loss, make_episode

PARENT = "4f81404c858ed840303050a0a7e98d2c927211d1d07d3d0c1829e434dd07cbcc"
LIBRARY = "benchmarks/prior_rounds/library/unified_v5.json"


class GradientProbe(SparseTabularCausalPFN):
    def loss_components(self, *args, **kwargs):
        return super().loss_components(*args, **kwargs, return_attached=True)


def calibrate(checkpoint, path, part, device):
    torch.set_num_threads(1)
    disable_cudnn_attention()
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    m = GradientProbe.from_checkpoint(ckpt, device).train()
    assert m.cfg.cate_loss_type == "rmse_mse" and m.cfg.cate_loss_normalize
    m.cfg = replace(m.cfg, cate_loss_type="mse")
    prior = dict(ckpt["prior"], library_path=LIBRARY)
    del ckpt
    sizes = np.rint(
        np.exp(np.random.default_rng(7781301).uniform(np.log(1000), np.log(5000), 144))
    ).astype(int)
    with path.open("x") as f:
        for i in range(part, len(sizes), 2):
            seed = 63000102 + i
            torch.manual_seed(seed)
            ep = make_episode(prior, seed, sizes[i])
            total, items = loss(m, ep, device)
            record = {
                "seed": seed,
                "ot": ep["meta"]["outcome_type"],
                "n": int(sizes[i]),
                "p": ep["meta"]["p"],
            }
            for key in ("cate", "ard_cate"):
                value = items["attached"][key]
                mse = items[key + "_loss"]
                grads = torch.autograd.grad(
                    value,
                    tuple(m.parameters()),
                    retain_graph=(key == "cate"),
                    allow_unused=True,
                )
                norm2 = float(
                    torch.stack(
                        [g.square().sum() for g in grads if g is not None]
                    ).sum()
                )
                # For R=normalized MSE, grad(R+.5*sqrt(R+.0001)) =
                # (1+.25/sqrt(R+.0001)) grad(R) before roundoff.
                factor = 1 + 0.25 / np.sqrt(float(mse) + 0.0001)
                record[key] = {
                    "mse": float(mse),
                    "pure_norm": float(np.sqrt(norm2)),
                    "mixed_norm": float(np.sqrt(norm2) * factor),
                }
                del grads, value
            f.write(json.dumps(record, allow_nan=False) + "\n")
            f.flush()
            del items, total, ep
            if i % 24 < 2:
                print(i, record, flush=True)


def weights(paths):
    rows = sorted(
        [json.loads(l) for path in paths for l in Path(path).read_text().splitlines()],
        key=lambda r: r["seed"],
    )
    if [r["seed"] for r in rows] != list(range(63000102, 63000102 + 144)):
        raise ValueError("need all 144 calibration seeds once each")
    result = {}
    for key in ("cate", "ard_cate"):
        v = np.array([[r[key][z + "_norm"] for z in ("mixed", "pure")] for r in rows])
        ratio = float(np.linalg.norm(v[:, 0]) / np.linalg.norm(v[:, 1]))
        if not np.isfinite(ratio) or ratio <= 1:
            raise ValueError("invalid match")
        result[key] = ratio
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("part", type=int, choices=[0, 1])
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    calibrate(args.checkpoint, args.out, args.part, args.device)
