"""Matched local v5 adaptation pilot. Experimental weights require PilotPFN.

Use a separate directory per variant. The production trainer and checkpoint
loader cannot accidentally resume these research outputs.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from oci.tabular_pfn.model import SparseTabularCausalPFN
from oci.tabular_pfn.training import _sample_episode_worker, disable_cudnn_attention

VARIANTS = ("v4", "v5", "gate", "mean", "both")


class PilotPFN(SparseTabularCausalPFN):
    variant = "v5"

    def _pair_multiplier(self, inputs, width):
        if self.variant not in ("gate", "both"):
            return super()._pair_multiplier(inputs, width)
        z = inputs[:, -4].abs() * 5
        cutoff = math.sqrt(2 * math.log(width * (width - 1) / 0.05))
        neural = self.cate_pair_gate_head(inputs).squeeze(-1)
        # Smooth alternative to hard max and hard clamp. Only the usual
        # learned path depends on embeddings. Masking follows in condition().
        return 0.001 + 0.999 * torch.logaddexp(neural, 8 * (z - cutoff)).sigmoid()

    def _arm_histogram(self, base_delta, delta_shift, sigma, scale):
        logits = super()._arm_histogram(base_delta, delta_shift, sigma, scale)
        if self.variant not in ("mean", "both"):
            return logits
        grid = self.centers
        center = (base_delta + delta_shift).clamp(grid[0], grid[-1])
        if scale.outcome_type == "continuous":
            values, target = grid, center
        else:
            values = scale.bin_values(grid)
            offset = center
            if scale.outcome_type == "rmst" and scale.rmst_full_support:
                left, right = scale._rmst_tail_factors()
                offset = (
                    center.clamp(-4, 4)
                    + (center + 4).clamp_max(0) * left
                    + (center - 4).clamp_min(0) * right
                )
            target = (scale.rate.logit() + offset).sigmoid()
        return mean_matched_logits(logits, grid, values, target)


def mean_matched_logits(logits, grid, values, target):
    """Tilt the solver distribution before attention to preserve the arm mean.

    E[arm value] increases monotonically with the tilt on the ordered grid.
    Use implicit differentiation for its root, avoiding a large solver tape.
    Keep targets just inside the grid where a finite tilt is possible.
    """
    eps = 1.0e-4
    target = target.clamp(values[..., 0] + eps, values[..., -1] - eps)
    with torch.no_grad():
        hi = torch.full_like(target, 128.0)
        lo = -hi
        for _ in range(22):
            mid = (hi + lo) * 0.5
            prob = (logits + mid.unsqueeze(-1) * grid).softmax(-1)
            below = (prob * values).sum(-1) < target
            lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        tilt = (hi + lo) * 0.5
    if torch.is_grad_enabled():
        prob = (logits + tilt.unsqueeze(-1) * grid).softmax(-1)
        mean = (prob * values).sum(-1)
        deriv = (prob * (values - mean.unsqueeze(-1)) * grid).sum(-1).detach()
        residual = target - mean
        tilt = tilt + (residual - residual.detach()) / deriv.clamp_min(1.0e-6)
    return logits + tilt.unsqueeze(-1) * grid


def make_episode(prior, seed, n):
    return _sample_episode_worker((seed, int(n), 128, None, prior, None))


def loss(model, ep, device):
    def tensor(a):
        return torch.as_tensor(a, device=device)

    n = len(ep["t"]) - 128
    x, mask = tensor(ep["X"]), tensor(ep["M"])
    ot = ep["meta"]["outcome_type"]
    logits, prop, scale, mem = model(
        x[:n],
        tensor(ep["t"][:n]),
        tensor(ep["y"][:n]),
        x[n:],
        M_ctx=mask[:n],
        M_q=mask[n:],
        outcome_type=ot,
        role_hints=ep.get("role_hints"),
        event_ctx=tensor(ep["event"][:n]) if ot == "rmst" else None,
    )
    return model.loss_components(
        logits,
        prop,
        scale,
        tensor(np.stack([ep["true_y0"][n:], ep["true_y1"][n:]], 1)),
        tensor(ep["true_propensity"][n:]),
        role_logits=mem.role_logits,
        nuis_screen_logits=mem.nuis_screen_logits,
        mod_screen_logits=mem.mod_screen_logits,
        true_roles=tensor(ep.get("role_targets", ep["roles"])),
        ard_tau=mem.last_ard_tau,
    )


def train(args, variant):
    start = time.monotonic()
    source = args.checkpoint
    saved = torch.load(source, map_location="cpu", weights_only=False)
    model = PilotPFN.from_checkpoint(saved, args.device)
    model.variant = variant
    model.train()
    opt = torch.optim.AdamW(model.parameters())
    opt.load_state_dict(saved["optimizer"])
    prior = dict(saved["prior"])
    version = 4 if variant == "v4" else 5
    prior["library_path"] = f"benchmarks/prior_rounds/library/unified_v{version}.json"
    lr = opt.param_groups[0]["lr"]
    out = args.out / variant
    out.mkdir(parents=True, exist_ok=True)
    if (out / "pilot.pt").exists():
        raise FileExistsError(out)
    config = {
        "variant": variant,
        "prior": prior,
        "parent_step": saved["step"],
        "parent_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "library_sha256": hashlib.sha256(
            Path(prior["library_path"]).read_bytes()
        ).hexdigest(),
        "lr": lr,
        "steps": args.steps,
        "batch": args.batch,
        "seed": args.seed,
    }
    (out / "design.json").write_text(json.dumps(config, indent=2))
    print("start", variant, config, flush=True)
    rng = np.random.default_rng(args.seed)
    sizes = np.rint(
        np.exp(rng.uniform(np.log(1000), np.log(5000), args.steps * args.batch))
    ).astype(int)
    with (out / "history.jsonl").open("x") as f:
        for step in range(args.steps):
            opt.zero_grad(set_to_none=True)
            logs = []
            for j in range(args.batch):
                i = step * args.batch + j
                seed = args.seed + i
                torch.manual_seed(seed)
                ep = make_episode(prior, seed, sizes[i])
                val, parts = loss(model, ep, args.device)
                (val / args.batch).backward()
                meta = ep["meta"]
                logs.append(
                    {
                        "seed": seed,
                        "n": int(sizes[i]),
                        "p": meta["p"],
                        "ot": meta["outcome_type"],
                        "law": meta["effect_structure"],
                        "reserved": meta.get("reserved_modifiers", 0),
                        "loss": float(val.detach()),
                        "rmse": float(parts["cate_rmse_norm"]),
                    }
                )
                del ep, val, parts
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            row = {
                "step": step + 1,
                "grad_norm": float(norm),
                "studies": logs,
                "elapsed": time.monotonic() - start,
                "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
            }
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            if step < 3 or (step + 1) % 4 == 0:
                print(
                    variant,
                    step + 1,
                    round(row["elapsed"], 2),
                    round(row["peak_gb"], 2),
                    round(row["grad_norm"], 3),
                    flush=True,
                )
    torch.save(
        {
            "pilot_spec": config,
            "weights": model.state_dict(),
            "model": saved["model"],
            "prior": prior,
        },
        out / "pilot.pt",
    )
    print("done", variant, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--seed", type=int, default=18460820)
    args = parser.parse_args()
    disable_cudnn_attention()
    torch.set_num_threads(1)
    for name in args.variants:
        train(args, name)
