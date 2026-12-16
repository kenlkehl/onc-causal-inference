"""Matched full-network training experiment. Supports torchrun and recovery.

All arms load one trusted mixed PFN including its original AdamW state. Files
in the output tree are experimental and cannot replace a production run.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist

from oci.tabular_pfn import training as tr
from oci.tabular_pfn.distributed import training_session
from oci.tabular_pfn.model import SparseTabularCausalPFN
from oci.tabular_pfn.survival_curve import ENDS, CurveHead
from scripts.joint_survival import (
    ARMS,
    BATCH,
    QUERY,
    JointPFN,
    generate,
    schedule,
    signature,
    study_loss,
)
from scripts.pilot_survival_curves import WEIGHTS, load_head
from scripts.prepare_survival_curves import (
    ROOT,
    SOURCES,
    atomic_json,
    digest,
    set_device,
)

SCHEMA = "joint_survival_experiment_v1"
FILES = (
    *SOURCES,
    "oci/tabular_pfn/training.py",
    "oci/tabular_pfn/outcomes.py",
    "oci/tabular_pfn/distributed.py",
    "oci/longitudinal/model.py",
    "scripts/joint_survival.py",
    "scripts/pilot_survival_curves.py",
    "scripts/train_joint_survival.py",
    "scripts/prepare_survival_curves.py",
    "synthetic_data/designs/nemotron_5000.json.gz",
)


def config(args):
    return {
        "schema": SCHEMA,
        "steps": args.steps,
        "max_context": args.max_context,
        "query": QUERY,
        "batch": BATCH,
        "head_lr": args.head_lr,
        "backbone_sha": digest(args.backbone),
        "head_sha": {k: digest(args.heads / (k + ".pt")) for k in ARMS[1:]}
        if args.heads
        else {},
        "objective": WEIGHTS,
        "ends": list(ENDS),
        "files": {k: digest(ROOT / k) for k in FILES},
    }


def initial(backbone_path, sha, heads, mode, device):
    # Use a fresh CPU file mapping each time. Optimizer.load_state_dict can
    # alias storage on CPU. No updates from another arm are allowed here.
    state = torch.load(backbone_path, map_location="cpu", mmap=True, weights_only=False)
    settings = state["settings"]
    if (
        state["prior"]["survival_estimand"] != "rmst"
        or not state["optimizer"]
        or settings["grad_accum_steps"] != BATCH
        or settings["query_size"] != QUERY
        or settings["selection_metric"] != "macro_relative_cate_rmse_v1"
        or tr._prior_library_sha256(tr.saved_prior_config(state))
        != state["prior_library_sha256"]
    ):
        raise ValueError(
            "This comparison requires the mixed Round 1 preset and optimizer"
        )
    backbone = SparseTabularCausalPFN.from_checkpoint(state, device)
    head = None
    if mode != "scalar":
        if heads is None:
            torch.manual_seed(18861)
            head = CurveHead(direct=mode == "direct").to(device)
        else:
            head, _ = load_head(heads / (mode + ".pt"), sha, device, mode)
    net = JointPFN(backbone, mode, head)
    optimizer = torch.optim.AdamW(backbone.parameters())
    optimizer.load_state_dict(state["optimizer"])
    if head is not None:
        optimizer.add_param_group({"params": head.parameters(), "weight_decay": 0.01})
    return net, optimizer, state["prior"], settings, int(state["step"])


def rates(settings, origin, step, head_lr):
    elapsed = origin + step
    warmup = settings["warmup_steps"]
    if elapsed <= warmup:
        lr = settings["lr"] * elapsed / warmup
    else:
        fraction = min(1.0, (elapsed - warmup) / max(45000 - warmup, 1))
        lr = settings["lr"] * (0.05 + 0.475 * (1.0 + math.cos(math.pi * fraction)))
    # Fine-tune the already trained head at a fixed rate. No monitor tuning.
    return lr, head_lr


def local_tasks(tasks, group):
    # Rank assignment independent of fitted arm. Both temporal heads
    # evaluate two orientations and may recompute on long sequences.
    cost = [
        (2100 + n) * (3 if k == "rmst" and n > 1400 else 2 if k == "rmst" else 1)
        for k, _, n, _ in tasks
    ]
    return group.local_indices(cost)


def _save(path, record):
    tmp = path.with_suffix(".part")
    torch.save(record, tmp)
    tmp.replace(path)


def global_hash(records, group, device):
    # Gather fingerprints in study order. Each global episode occurs once.
    local = torch.zeros(BATCH, 33, dtype=torch.int32, device=device)
    for j, fingerprint in records.items():
        local[j] = torch.tensor(
            [1, *bytes.fromhex(fingerprint)], dtype=torch.int32, device=device
        )
    if group.size > 1:
        dist.all_reduce(local)
    if not (local[:, 0] == 1).all():
        raise RuntimeError("Draw omitted or repeated across ranks")
    return hashlib.sha256(local[:, 1:].byte().cpu().numpy().tobytes()).hexdigest()


def _norm(module):
    grads = [p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(grads).norm()) if grads else 0.0


def read_model(path, device, *, expect=None):
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if saved["config"]["schema"] != SCHEMA or saved["config"]["ends"] != list(ENDS):
        raise ValueError("Incompatible joint experiment")
    mode = saved["mode"]
    if expect is not None and mode != expect:
        raise ValueError("Unexpected arm")
    backbone = SparseTabularCausalPFN.from_checkpoint(saved, device)
    head = None
    if mode != "scalar":
        head = CurveHead(direct=mode == "direct").to(device)
        head.load_state_dict(saved["head"], strict=True)
        if head.horizons.tolist() != list(ENDS):
            raise ValueError("Unexpected interval endpoints")
    return JointPFN(backbone, mode, head).eval(), saved


def train(args, settings, group, mode, replicate):
    started = time.monotonic()
    device = torch.device(args.device)
    net, opt, prior, run, origin = initial(
        args.backbone, settings["backbone_sha"], args.heads, mode, device
    )
    dest = args.out / f"rep{replicate}" / mode
    dest.mkdir(exist_ok=True, parents=True)
    cfg = {
        **settings,
        "replicate": replicate,
        "world_size": group.size,
        "origin": origin,
    }
    path = dest / "latest.pt"
    history = []
    # All ranks decide whether to resume before any rank writes checkpoints.
    group.barrier()
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if saved["config"] != cfg or saved["mode"] != mode:
            raise ValueError("Incompatible resume. Choose a fresh output directory.")
        net.backbone.load_state_dict(saved["weights"])
        if net.head is not None:
            net.head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["optimizer"])
        history = saved["history"]
        if [r["step"] for r in history] != list(range(1, saved["step"] + 1)):
            raise ValueError("Incomplete pilot history")
        del saved
    elif (dest / "metrics.json").exists():
        raise ValueError("No matching recovery state")
    group.sync_model(net)
    net.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    group.log(
        mode, replicate, "starting at", len(history), "of", args.steps, flush=True
    )
    for step in range(
        len(history) + 1, min(args.stop_after or args.steps, args.steps) + 1
    ):
        start = time.monotonic()
        lr = rates(run, origin, step, args.head_lr)
        for pg, value in zip(opt.param_groups, lr):
            pg["lr"] = value
        opt.zero_grad(set_to_none=True)
        tasks = schedule(step, replicate, args.max_context)
        owned = local_tasks(tasks, group)
        records = {}
        acc = {
            "binary": 0.0,
            "continuous": 0.0,
            "rmst": 0.0,
            "hints": 0,
            "survival_grad": 0.0,
        }
        # First survival observation on its rank has an isolated, measurable
        # gradient. Do not measure a sum of unrelated endpoint gradients.
        for idx, j in enumerate(sorted(owned, key=lambda i: tasks[i][0] != "rmst")):
            ep = generate(tasks[j], prior)
            records[j] = signature(ep)
            loss, _ = study_loss(net, ep)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at {mode} {step} {j}")
            (loss / BATCH).backward()
            kind = tasks[j][0]
            acc[kind] += float(loss.detach()) / (6 if kind == "binary" else 3)
            acc["hints"] += int(ep.get("role_hints") is not None)
            if idx == 0 and kind == "rmst" and (step <= 3 or step % 25 == 0):
                acc["survival_grad"] += _norm(net.backbone) * BATCH
            del loss, ep
        sample_digest = global_hash(records, group, device)
        group.sum_gradients(net.parameters(), device)
        total = group.metrics(device, acc, {})
        if (step <= 3 or step % 25 == 0) and not total["survival_grad"] > 0:
            raise RuntimeError("Survival pathway has no backbone gradient")
        grad = torch.nn.utils.clip_grad_norm_(
            net.backbone.parameters(), 1.0, error_if_nonfinite=True
        )
        hg = (
            torch.nn.utils.clip_grad_norm_(
                net.head.parameters(), 1.0, error_if_nonfinite=True
            )
            if net.head
            else 0.0
        )
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        row = {
            **total,
            "step": step,
            "seconds": time.monotonic() - start,
            "draw": sample_digest,
            "lr": lr[0],
            "grad": float(grad),
            "head_grad": float(hg),
        }
        history.append(row)
        saving = (
            step == args.steps
            or step % args.save_every == 0
            or step == args.stop_after
            or step == 1
        )
        if step <= 5 or step % 10 == 0 or saving:
            group.log(
                mode,
                replicate,
                step,
                *(
                    f"{k}={row[k]:.4g}"
                    for k in (
                        "seconds",
                        "binary",
                        "continuous",
                        "rmst",
                        "grad",
                        "head_grad",
                        "survival_grad",
                    )
                ),
                "elapsed",
                round(time.monotonic() - started, 1),
                flush=True,
            )
        if saving:
            peaks = group.metrics(
                device,
                {},
                {
                    "peak_gb": [
                        torch.cuda.max_memory_allocated() / 1e9
                        if device.type == "cuda"
                        else 0.0
                    ]
                },
            )
            if group.primary:
                report = dict(
                    step=step, config=cfg, mode=mode, history=history, **peaks
                )
                payload = dict(
                    **report,
                    model=vars(net.backbone.cfg),
                    prior=prior,
                    weights=net.backbone.state_dict(),
                    head=net.head.state_dict() if net.head else None,
                )
                _save(path, dict(**payload, optimizer=opt.state_dict()))
                if step in (args.steps, args.steps // 2):
                    _save(dest / f"step{step}.pt", payload)
                atomic_json(dest / "metrics.json", report)
            group.barrier()
    if group.primary:
        group.log(mode, replicate, "complete to", len(history), flush=True)
    group.barrier()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", type=Path, required=True)
    p.add_argument(
        "--heads",
        type=Path,
        help="directory with paired direct.pt and curve.pt. Omit for a cold head start",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--replicates", type=int, nargs="+", default=[0])
    p.add_argument(
        "--modes", nargs="+", choices=ARMS, default=["curve", "direct", "scalar"]
    )
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--max-context", type=int, default=3200)
    p.add_argument("--head-lr", type=float, default=0.00025)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--gpu-memory", type=float, default=0.94)
    args = p.parse_args()
    if min(args.steps, args.save_every, args.head_lr, args.stop_after or 1) <= 0:
        p.error("Expected positive training parameters")
    tr.disable_cudnn_attention()
    with training_session(args.device) as group:
        set_device(args.device, args.gpu_memory)
        cfg = config(args)
        for seed in args.replicates:
            for mode in args.modes:
                train(args, cfg, group, mode, seed)
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
