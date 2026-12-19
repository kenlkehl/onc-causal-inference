"""Paired tabular adaptation from the trusted v4 parent. No production writes."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from oci.tabular_pfn.model import SparseTabularCausalPFN
from scripts.pfn_v5_pilot import disable_cudnn_attention, loss, make_episode

from .calibrate import LIBRARY, PARENT, weights

SEEDS = (18460820, 28136400, 33176200)
FACTORS = ("mse", "head", "bayes")
VARIANTS = (
    "base",
    "mse",
    "head",
    "bayes",
    "mse_head",
    "mse_bayes",
    "head_bayes",
    "all",
    "unscaled",
)
V5_HASH = "8f996f1b6bef81ffdb3c891c6114b48f65c4ae88157fa4abed9628f107ec8265"


def factors(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    return set(FACTORS if variant == "all" else variant.split("_"))


def model_for(saved, variant, device):
    flags = factors(variant)
    if flags & {"head", "bayes"}:
        from .estimator import Estimator

        model = Estimator.from_checkpoint(saved, device)
        model.use_head = "head" in flags
        model.use_bayes = "bayes" in flags
        return model
    return SparseTabularCausalPFN.from_checkpoint(saved, device)


def sample_digest(ep):
    sha = hashlib.sha256()
    for key in (
        "X",
        "M",
        "t",
        "y",
        "event",
        "true_y0",
        "true_y1",
        "true_propensity",
        "role_hints",
        "roles",
        "role_targets",
    ):
        if ep.get(key) is not None:
            a = np.ascontiguousarray(ep[key])
            sha.update(str((key, a.shape, a.dtype.str)).encode())
            sha.update(a.data)
    return sha.hexdigest()


def digest_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def configure(model, variant, matched):
    cfg = model.cfg
    if not (
        cfg.cate_loss_normalize and cfg.cate_loss_type == "rmse_mse" and cfg.enable_rmst
    ):
        raise ValueError("unexpected parent loss or RMST configuration")
    if "mse" in factors(variant):
        model.cfg = replace(
            cfg,
            cate_loss_type="mse",
            cate_loss_weight=cfg.cate_loss_weight * matched["cate"],
            ard_cate_loss_weight=cfg.ard_cate_loss_weight * matched["ard_cate"],
        )
    elif variant == "unscaled":
        model.cfg = replace(cfg, cate_loss_type="mse")


def train(args, variant):
    dest = args.out / str(args.seed) / variant
    dest.mkdir(exist_ok=True, parents=True)
    match = weights([args.out / "calibration0.jsonl", args.out / "calibration1.jsonl"])
    beginning = time.monotonic()
    if digest_file(args.checkpoint) != PARENT or digest_file(LIBRARY) != V5_HASH:
        raise ValueError("wrong parent or v5 library")
    parent = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = model_for(parent, variant, args.device).train()
    configure(model, variant, match)
    opt = torch.optim.AdamW(model.parameters())
    opt.load_state_dict(parent["optimizer"])
    prior = dict(parent["prior"], library_path=LIBRARY)
    spec = {
        "variant": variant,
        "seed": args.seed,
        "steps": args.steps,
        "batch": 12,
        "parent_step": parent["step"],
        "parent": PARENT,
        "library": V5_HASH,
        "query": 128,
        "lr": opt.param_groups[0]["lr"],
        "match": match,
        "model": asdict(model.cfg),
        "prior": prior,
    }
    del parent
    out = dest / "research.pt"
    if out.exists():
        ckpt = torch.load(out, map_location="cpu", weights_only=False)
        if ckpt["spec"] != spec:
            raise ValueError("different experiment exists")
        print("already finished", dest, flush=True)
        return
    spec_path = dest / "design.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != json.loads(
        json.dumps(spec)
    ):
        raise ValueError("different experiment exists")
    spec_path.write_text(json.dumps(spec, indent=2))
    resume = dest / "progress.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["spec"] != spec:
            raise ValueError("mismatched recovery")
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        rows = state["rows"]
        del state
    else:
        rows = []
    print("begin", dest, len(rows), match, flush=True)
    if str(args.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    sizes = np.rint(
        np.exp(
            np.random.default_rng(args.seed).uniform(
                np.log(1000), np.log(5000), args.steps * 12
            )
        )
    ).astype(int)
    with (dest / "history.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        for step in range(len(rows), args.steps):
            opt.zero_grad(set_to_none=True)
            studies = []
            for j in range(12):
                i = step * 12 + j
                seed = args.seed + i
                torch.manual_seed(seed)
                ep = make_episode(prior, seed, sizes[i])
                sha = sample_digest(ep)
                val, parts = loss(model, ep, args.device)
                (val / 12).backward()
                meta = ep["meta"]
                studies.append(
                    {
                        "seed": seed,
                        "sha": sha,
                        "n": int(sizes[i]),
                        "p": meta["p"],
                        "ot": meta["outcome_type"],
                        "law": meta["effect_structure"],
                        "loss": float(val.detach()),
                        "rmse": float(parts["cate_rmse_norm"]),
                        "effect_loss": float(
                            parts["weighted_cate"] + parts["weighted_ard_cate"]
                        ),
                        "gain": float(parts["gain_vs_constant_raw"]),
                    }
                )
                if hasattr(model, "pair_diagnostics"):
                    studies[-1]["pair"] = model.pair_diagnostics
                if hasattr(model, "mean_diagnostics"):
                    studies[-1]["mean"] = model.mean_diagnostics
                del ep, val, parts
            norm = float(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
            )
            opt.step()
            row = {
                "step": step + 1,
                "grad_norm": norm,
                "studies": studies,
                "seconds": time.monotonic() - beginning,
            }
            if str(args.device).startswith("cuda"):
                row["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
            rows.append(row)
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            print(
                args.seed,
                variant,
                step + 1,
                round(row["seconds"], 1),
                round(norm, 4),
                flush=True,
            )
            if (step + 1) % 8 == 0 and step + 1 < args.steps:
                tmp = dest / "progress.tmp"
                torch.save(
                    {
                        "spec": spec,
                        "rows": rows,
                        "optimizer": opt.state_dict(),
                        "weights": model.state_dict(),
                    },
                    tmp,
                )
                tmp.replace(resume)
    tmp = dest / "final.tmp"
    torch.save(
        {
            "spec": spec,
            "model": spec["model"],
            "prior": prior,
            "weights": model.state_dict(),
        },
        tmp,
    )
    tmp.replace(out)
    resume.unlink(missing_ok=True)
    print("done", dest, digest_file(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("variants", choices=VARIANTS, nargs="+")
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.steps <= 0:
        p.error("expected positive steps")
    disable_cudnn_attention()
    torch.set_num_threads(1)
    for name in args.variants:
        train(args, name)
