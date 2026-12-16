"""Fit and inspect survival pilot heads on precomputed tabular PFN features.

Five model variants use the same initialization, queries, shuffled batches and
optimization schedule. A single final epoch is reported. Development metrics
never determine a checkpoint. See docs/survival_curve_pilot.md.
"""

from __future__ import annotations

import argparse
import math
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from oci.tabular_pfn.survival_curve import (
    DAYS_PER_UNIT,
    ENDS,
    LANDMARK_IDX,
    LANDMARKS,
    N_INPUTS,
    PILOT_SCHEMA,
    CurveHead,
    curve_losses,
    curve_values,
    mean_losses,
    observed_nll,
)
from scripts.prepare_survival_curves import (
    ROOT,
    atomic_json,
    digest,
    read_split,
    set_device,
)

ENCODER = "oci/tabular_pfn/survival_curve.py"
ARCHIVED_ENCODER = "6b7d1499a73eb604a3fa85631711153e740db7e13ab888e473a333c5bd7b4c35"
WEIGHTS = {"observed": 1.0, "survival": 4.0, "arm_rmst": 8.0, "benefit": 16.0}
MODES = ("curve", "direct", "observed", "curve_rmst", "risk_sets")
LABELS = ("features", "treatment", "days", "event", "survival", "rmst")


@dataclass(frozen=True)
class TrainingConfig:
    mode: str
    seed: int = 18861
    epochs: int = 12
    batch: int = 256
    width: int = 48
    lr: float = 0.002

    def __post_init__(self):
        if (
            self.mode not in MODES
            or min(self.epochs, self.batch, self.width) < 1
            or self.width % 4
        ):
            raise ValueError("Invalid curve training configuration")
        if not 0 < self.lr < 1:
            raise ValueError("Invalid learning rate")


def head_inputs(mode, features):
    if mode == "risk_sets":
        # Remove the three frozen PFN channels in both arms at every date.
        features = features.clone()
        features[..., -3:] = 0
    return features


def objective(mode, pred, batch):
    # Each control reads only the fields it needs. In particular observed-only
    # training never reads a counterfactual label.
    if mode == "direct":
        terms = mean_losses(pred, batch["rmst"], support=batch.get("support"))
    elif mode == "curve_rmst":
        terms = mean_losses(
            curve_values(pred)[1], batch["rmst"], support=batch.get("support")
        )
    elif mode == "observed":
        terms = {
            "observed": observed_nll(
                pred, batch["treatment"], batch["days"], batch["event"]
            ).mean()
        }
    elif mode in ("curve", "risk_sets"):
        terms = curve_losses(
            pred,
            batch["treatment"],
            batch["days"],
            batch["event"],
            batch["survival"],
            batch["rmst"],
            support=batch.get("support"),
        )
    else:
        raise ValueError("Unknown curve objective")
    return sum(WEIGHTS[k] * v for k, v in terms.items()), terms


def _tensor_data(arrays, device):
    result = {k: torch.from_numpy(arrays[k]).flatten(0, 1).to(device) for k in LABELS}
    support = torch.from_numpy(arrays["support"]).to(device)
    result["support"] = support.repeat_interleave(arrays["features"].shape[1], dim=0)
    return result


@torch.inference_mode()
def development(head, mode, dev):
    head.eval()
    raw = torch.cat([head(head_inputs(mode, x)) for x in dev["features"].split(256)], 0)
    s, m = (None, raw) if mode == "direct" else curve_values(raw)
    err = m[..., list(LANDMARK_IDX)] - dev["rmst"][..., list(LANDMARK_IDX)]
    tau = err[:, 1] - err[:, 0]
    out = {
        "rmse_days": tau.square().mean(0).sqrt().tolist(),
        "norm_rmse": float((tau / tau.new_tensor(LANDMARKS)).square().mean().sqrt()),
        "arm_norm_rmse": float(
            (err / err.new_tensor(LANDMARKS)).square().mean().sqrt()
        ),
    }
    if s is not None:
        out["survival_rmse"] = float((s - dev["survival"]).square().mean().sqrt())
    return out


def _save(path, head, cfg, train_info, dev_info, history):
    temp = path.with_suffix(".partial")
    state = {
        "schema": PILOT_SCHEMA,
        "config": asdict(cfg),
        "ends": list(ENDS),
        "n_inputs": N_INPUTS,
        "days_per_unit": DAYS_PER_UNIT,
        "landmarks": list(LANDMARKS),
        "train": train_info,
        "dev": dev_info,
        "history": history,
        "weights": WEIGHTS,
        "training_sha256": digest(Path(__file__)),
        "encoder_sha256": digest(ROOT / ENCODER),
        "state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
    }
    torch.save(state, temp)
    temp.replace(path)


def load_head(
    path: Path,
    backbone_sha256: str,
    device: str,
    mode: str = "curve",
    *,
    allow_historical=False,
):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    historical = saved.get("schema") == "tabular_curve_pilot_v1"
    expected = ARCHIVED_ENCODER if historical else digest(ROOT / ENCODER)
    if historical and not allow_historical:
        raise ValueError(
            "Archived feature definitions require explicit --allow-historical"
        )
    if (
        not historical
        and (
            saved.get("schema") != PILOT_SCHEMA
            or saved.get("encoder_sha256") != expected
        )
    ) or any(
        saved.get(key, {}).get("sources", {}).get(ENCODER) != expected
        for key in ("train", "dev")
    ):
        raise ValueError("Incompatible survival encoder SHA-256")
    if historical:
        warnings.warn(
            "Replaying archived v1 features with known temporal and risk-set limitations"
        )
    if (
        saved.get("ends") != list(ENDS)
        or saved.get("landmarks") != list(LANDMARKS)
        or saved.get("n_inputs") != N_INPUTS
        or saved.get("days_per_unit") != DAYS_PER_UNIT
        or saved["config"]["mode"] != mode
    ):
        raise ValueError("Incompatible survival head, endpoint, or time convention")
    if saved["train"]["backbone_sha256"] != backbone_sha256:
        raise ValueError("This head requires its original frozen PFN")
    cfg = TrainingConfig(**saved["config"])
    head = CurveHead(direct=mode == "direct", width=cfg.width, historical=historical)
    head.load_state_dict(saved["state_dict"], strict=True)
    if not torch.equal(head.horizons, torch.tensor(ENDS, dtype=head.horizons.dtype)):
        raise ValueError("Checkpoint uses incompatible interval edges")
    return head.to(device).eval(), saved


def fit(cfg: TrainingConfig, train, dev, train_info, dev_info, directory: Path):
    if any(
        d.get("sources", {}).get(ENCODER) != digest(ROOT / ENCODER)
        for d in (train_info, dev_info)
    ):
        raise ValueError("Feature cache and training use different survival encoders")
    if train_info["backbone_sha256"] != dev_info["backbone_sha256"]:
        raise ValueError("Training and development used different backbones")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{cfg.mode}.pt"
    if path.exists():
        raise FileExistsError(f"{path} already exists. Use a new output directory")
    torch.manual_seed(cfg.seed)
    rng = torch.Generator().manual_seed(cfg.seed + 1)
    device = train["features"].device
    head = CurveHead(direct=cfg.mode == "direct", width=cfg.width).to(device)
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in head.parameters() if p.ndim > 1],
                "weight_decay": 0.01,
            },
            {
                "params": [p for p in head.parameters() if p.ndim <= 1],
                "weight_decay": 0.0,
            },
        ],
        lr=cfg.lr,
    )
    total = len(train["features"])
    steps = cfg.epochs * math.ceil(total / cfg.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=0.05 * cfg.lr
    )
    start = time.monotonic()
    history = []
    print(
        cfg.mode,
        "parameters",
        sum(p.numel() for p in head.parameters()),
        "queries",
        total,
        "updates",
        steps,
        flush=True,
    )
    for epoch in range(1, cfg.epochs + 1):
        head.train()
        logs = {}
        indices = torch.randperm(total, generator=rng).to(device)
        for idx in indices.split(cfg.batch):
            batch = {k: v.index_select(0, idx) for k, v in train.items()}
            opt.zero_grad(set_to_none=True)
            pred = head(head_inputs(cfg.mode, batch["features"]))
            loss, terms = objective(cfg.mode, pred, batch)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            sched.step()
            for k, v in {**terms, "loss": loss, "grad_norm": norm}.items():
                logs[k] = logs.get(k, 0.0) + v.detach() * len(idx)
        stats = {k: float(v / total) for k, v in logs.items()}
        metrics = development(head, cfg.mode, dev)
        history.append({"epoch": epoch, "train": stats, "dev": metrics})
        print(
            cfg.mode,
            "epoch",
            epoch,
            "loss",
            round(stats["loss"], 5),
            "dev normalized RMSE",
            round(metrics["norm_rmse"], 5),
            "elapsed",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        atomic_json(
            directory / f"{cfg.mode}.json", {"config": asdict(cfg), "history": history}
        )
    _save(path, head, cfg, train_info, dev_info, history)
    loaded, metadata = load_head(
        path, train_info["backbone_sha256"], str(device), cfg.mode
    )
    for key, param in head.state_dict().items():
        if not torch.equal(param, loaded.state_dict()[key]):
            raise RuntimeError("Survival head round-trip failed")
    print(cfg.mode, digest(path), "verified", flush=True)
    return metadata["history"]


def train_heads(args):
    arrays, train_studies, train_info = read_split(args.cache, "train", args.studies)
    train = _tensor_data(arrays, args.device)
    del arrays
    arrays, dev_studies, dev_info = read_split(args.cache, "dev")
    if {s["seed"] for s in train_studies} & {s["seed"] for s in dev_studies}:
        raise ValueError("Study overlap across splits")
    dev = _tensor_data(arrays, args.device)
    for mode in args.modes:
        fit(
            TrainingConfig(
                mode, args.seed, args.epochs, args.batch, args.width, args.lr
            ),
            train,
            dev,
            train_info,
            dev_info,
            args.out,
        )
    if torch.device(args.device).type == "cuda":
        print("Peak MiB", round(torch.cuda.max_memory_allocated() / 1024**2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--device", default="cpu")
    p.add_argument("--gpu-memory", type=float, default=0.12)
    p.add_argument("--studies", type=int)
    p.add_argument("--seed", type=int, default=18861)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--lr", type=float, default=0.002)
    args = p.parse_args()
    set_device(args.device, args.gpu_memory)
    train_heads(args)


if __name__ == "__main__":
    main()
