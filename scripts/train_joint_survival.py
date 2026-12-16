"""Matched native survival experiment. Supports torchrun and recovery.

All arms load one trusted mixed PFN including its original AdamW state. Files
in the output tree are experimental and cannot replace a production run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist

from oci.tabular_pfn import training as tr
from oci.tabular_pfn.distributed import training_session
from oci.tabular_pfn.model import SparseTabularCausalPFN
from oci.tabular_pfn.native_survival import MODES, NativeSurvivalPFN
from oci.tabular_pfn.survival_curve import ENDS
from scripts.joint_survival import (
    BATCH,
    QUERY,
    generate,
    schedule,
    signature,
    study_loss,
)
from scripts.native_survival_objective import MEASUREMENTS, OBJECTIVE, accumulate
from scripts.prepare_survival_curves import (
    ROOT,
    SOURCES,
    atomic_json,
    digest,
    set_device,
)

SCHEMA = "native_survival_experiment_v2"
FILES = (
    *SOURCES,
    "oci/tabular_pfn/native_survival.py",
    "scripts/native_survival_objective.py",
    "causal_programs/program.py",
    "causal_programs/covariates.py",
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
        "schedule_steps": args.schedule_steps,
        "objective": OBJECTIVE,
        "ends": list(ENDS),
        "files": {k: digest(ROOT / k) for k in FILES},
    }


def head_groups(head, weight_decay):
    # GRU biases, linear biases and LayerNorm parameters are one-dimensional.
    params = list(head.parameters())
    return [
        {"params": [p for p in params if p.ndim > 1], "weight_decay": weight_decay},
        {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
    ]


def initial(backbone_path, mode, device, replicate, schedule_steps):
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
    recorded = settings.get("steps")
    if (
        recorded is not None
        and schedule_steps is not None
        and recorded != schedule_steps
    ):
        raise ValueError("Requested schedule differs from the production checkpoint")
    steps = recorded if recorded is not None else schedule_steps
    if steps is None or int(steps) <= int(state["step"]):
        raise ValueError(
            "Supply --schedule-steps from the original run for a legacy checkpoint"
        )
    settings = {**settings, "steps": int(steps)}
    backbone = SparseTabularCausalPFN.from_checkpoint(state, device)
    # Every rank constructs the identical new head on CPU. No pretrained
    # curve head, extra studies or optimizer state can enter one arm alone.
    torch.manual_seed(18861 + replicate)
    net = NativeSurvivalPFN(backbone, mode)
    optimizer = torch.optim.AdamW(backbone.parameters())
    optimizer.load_state_dict(state["optimizer"])
    for pg in head_groups(net.head, settings["weight_decay"]):
        optimizer.add_param_group(pg)
    return net, optimizer, state["prior"], settings, int(state["step"])


def rates(settings, origin, step, head_lr, pilot_steps):
    elapsed = origin + step
    warmup = settings["warmup_steps"]
    if elapsed <= warmup:
        lr = settings["lr"] * elapsed / warmup
    else:
        fraction = min(1.0, (elapsed - warmup) / max(settings["steps"] - warmup, 1))
        lr = settings["lr"] * (0.05 + 0.475 * (1.0 + math.cos(math.pi * fraction)))
    ramp = max(1, round(pilot_steps * 0.1))
    phase = (step - ramp) / max(pilot_steps - ramp, 1)
    gain = (
        step / ramp if step <= ramp else 0.1 + 0.45 * (1.0 + math.cos(math.pi * phase))
    )
    return lr, head_lr * gain


def local_tasks(tasks, group):
    # Survival studies measure component gradients on the same forward graph.
    # Rank assignment is independent of the arm's loss.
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


def head_digest(head):
    sha = hashlib.sha256()
    for key, tensor in head.state_dict().items():
        sha.update(key.encode())
        sha.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


# The December 16 native pilot predates the precision options. Allow only its
# complete file manifest paired with the tested backward-compatible model.
# New training, resume, and evaluation still require the exact source tree.
_DEC16_SOURCE_SHA = "03b4f60d99ede0192e5a94e49928394fb648a2e34f17d404c3356b838389624a"
_COMPATIBLE_MODEL_SHA = "bab3d50b0960cb4271186ad7e6fb388fa80b3cf402e921f425dd9e5b8655d266"


def read_model(path, device, *, expect=None, allow_historical=False):
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    cfg = saved.get("config", {})
    if cfg.get("schema") != SCHEMA or cfg.get("ends") != list(ENDS):
        raise ValueError("Incompatible native survival experiment")
    mode = saved["mode"]
    if expect is not None and mode != expect:
        raise ValueError("Unexpected arm")
    files = cfg["files"]
    old = (
        allow_historical
        and "ridge_precision" not in saved.get("model", {})
        and "attention_precision" not in saved.get("model", {})
        and hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == _DEC16_SOURCE_SHA
        and digest(ROOT / "oci/tabular_pfn/model.py") == _COMPATIBLE_MODEL_SHA
    )
    if old:
        warnings.warn("Replaying the December 16 native pilot with its original arithmetic")
    for name in (
        "oci/tabular_pfn/native_survival.py",
        "oci/tabular_pfn/survival_curve.py",
        "oci/tabular_pfn/model.py",
        "oci/tabular_pfn/ridge.py",
        "oci/tabular_pfn/outcomes.py",
        "oci/longitudinal/model.py",
    ):
        if old and name in ("oci/tabular_pfn/model.py", "oci/tabular_pfn/ridge.py"):
            continue
        if files.get(name) != digest(ROOT / name):
            raise ValueError(f"Incompatible prediction code for {name}")
    net = NativeSurvivalPFN(SparseTabularCausalPFN.from_checkpoint(saved, device), mode)
    net.head.load_state_dict(saved["head"], strict=True)
    return net.eval(), saved


def train(args, settings, group, mode, replicate):
    started = time.monotonic()
    device = torch.device(args.device)
    net, opt, prior, run, origin = initial(
        args.backbone, mode, device, replicate, args.schedule_steps
    )
    if origin + args.steps > run["steps"]:
        raise ValueError("Pilot extends beyond the original training schedule")
    dest = args.out / f"rep{replicate}" / mode
    dest.mkdir(exist_ok=True, parents=True)
    cfg = {
        **settings,
        "replicate": replicate,
        "world_size": group.size,
        "origin": origin,
        "schedule_steps": run["steps"],
        "initial_head_sha": head_digest(net.head),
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
        lr, head_lr = rates(run, origin, step, args.head_lr, args.steps)
        for i, pg in enumerate(opt.param_groups):
            pg["lr"] = lr if i == 0 else head_lr
        opt.zero_grad(set_to_none=True)
        tasks = schedule(step, replicate, args.max_context)
        owned = local_tasks(tasks, group)
        records = {}
        acc = {
            "binary": 0.0,
            "continuous": 0.0,
            "rmst": 0.0,
            "hints": 0,
            **{k: 0.0 for k in MEASUREMENTS},
        }
        for j in sorted(owned, key=lambda i: tasks[i][0] != "rmst"):
            ep = generate(tasks[j], prior)
            records[j] = signature(ep)
            kind = tasks[j][0]
            if kind == "rmst":
                value, stats = accumulate(net, ep)
                for key in MEASUREMENTS:
                    acc[key] += stats[key] / 3
            else:
                loss, _ = study_loss(net, ep)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at {mode} {step} {j}")
                (loss / BATCH).backward()
                value = float(loss.detach())
                del loss
            acc[kind] += value / (6 if kind == "binary" else 3)
            acc["hints"] += int(ep.get("role_hints") is not None)
            del ep
        sample_digest = global_hash(records, group, device)
        group.sum_gradients(net.parameters(), device)
        total = group.metrics(device, acc, {})
        if not math.isclose(
            total["survival_grad"], OBJECTIVE["backbone_norm"], rel_tol=1e-5
        ):
            raise RuntimeError("Survival gradient normalization failed")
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
            "lr": lr,
            "head_lr": head_lr,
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
        "--schedule-steps", type=int, help="Original LR schedule for legacy checkpoints"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--replicates", type=int, nargs="+", default=[3, 4, 5])
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--max-context", type=int, default=3200)
    p.add_argument("--head-lr", type=float, default=0.001)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--gpu-memory", type=float, default=0.94)
    args = p.parse_args()
    if min(args.steps, args.save_every, args.head_lr, args.stop_after or 1) <= 0:
        p.error("Expected positive training parameters")
    if (
        len(set(args.replicates)) != len(args.replicates)
        or len(set(args.modes)) != len(args.modes)
        or not math.isfinite(args.head_lr)
    ):
        p.error("Use unique replicates, unique modes and a finite head LR")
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
