"""Paired, unsealed tabular evaluation for the joint survival experiment."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from oci.tabular_pfn import training as tr
from oci.tabular_pfn.distributed import training_session
from oci.tabular_pfn.model import SparseTabularCausalPFN
from oci.tabular_pfn.native_survival import MODES, CURVE_MODES
from oci.tabular_pfn.outcomes import (
    evaluation_scale,
    normalize_rmst_followup,
    sample_training_role_hints,
)
from oci.tabular_pfn.survival_curve import (
    ENDS,
    LANDMARK_IDX,
    CurveInputs,
    curve_values,
    followup_support,
    observed_nll,
)
from scripts.joint_survival import (
    QUERY,
    JointPFN,
    scalar_prediction,
)
from scripts.prepare_survival_curves import ROOT, atomic_json, digest, set_device
from scripts.survival_curve_challenges import PANELS, cases, library_cases
from scripts.survival_curve_data import limit_context
from scripts.train_joint_survival import read_model

# The pilot consumes selection slots 64–111, 128–252 and 400–449.
# Use the production monitors and the remaining ranges for additional studies.
EXTRA = [
    *range(112, 128),
    *range(253, 256),
    *range(288, 384),
    *range(392, 400),
    *range(450, 512),
]
MONITORS = {
    "main": range(64),
    "small": range(256, 288),
    "extra": EXTRA[:-40],
    "large": [*range(384, 392), *EXTRA[-40:]],
}
SIZES = {
    **{k: len(v) for k, v in MONITORS.items()},
    **PANELS,
    "randomized": PANELS["library"],
}


def load_fits(args):
    ck = torch.load(args.backbone, map_location="cpu", weights_only=False, mmap=True)
    frozen = SparseTabularCausalPFN.from_checkpoint(ck, args.device).eval()
    prior = asdict(replace(tr.saved_prior_config(ck), design_split="held_out"))
    sha = digest(args.backbone)
    models = {"start": JointPFN(frozen, "scalar").eval()}
    versions = {"start": sha}
    common = None
    for rep in args.replicates:
        history = initial_head = None
        for mode in MODES:
            path = args.fits / f"rep{rep}" / mode / f"step{args.step}.pt"
            model, state = read_model(path, args.device, expect=mode)
            cfg = state["config"]
            if (
                state["step"] != args.step
                or cfg["replicate"] != rep
                or cfg["backbone_sha"] != sha
            ):
                raise ValueError("Checkpoint identity mismatch")
            if initial_head is not None and cfg["initial_head_sha"] != initial_head:
                raise ValueError("Unequal initialization")
            initial_head = cfg["initial_head_sha"]
            train = {
                k: v
                for k, v in cfg.items()
                if k not in ("replicate", "initial_head_sha")
            }
            if common is not None and train != common:
                raise ValueError("Training configurations differ")
            common = train
            if any(digest(ROOT / k) != h for k, h in cfg["files"].items()):
                raise ValueError("Incompatible code or training data")
            draws = [row["draw"] for row in state["history"]]
            if (history is not None and draws != history) or len(draws) != args.step:
                raise ValueError("Unpaired study sequence")
            history = draws
            name = f"{mode}{rep}"
            models[name] = model
            versions[name] = digest(path)
            del state
    return models, prior, versions


def monitor_task(panel, index, prior):
    seed = tr.selection_episode_seeds(512)[MONITORS[panel][index]]
    n = 20000 if panel == "large" else 800
    small = panel == "small"
    ep = tr._sample_episode_worker(
        (
            seed,
            n,
            QUERY,
            None if small else 500,
            prior,
            tr._small_p_family() if small else None,
        )
    )
    return seed, n, ep


def _points(net, ep, n, hints=None):
    z, _, sc, _ = scalar_prediction(net.backbone, ep, n, hints=hints)
    return net.backbone.risk_stats(z, sc)[0].double().cpu().numpy()


def _scalar_at(net, data, h):
    c = data.checked()
    t, d = normalize_rmst_followup(c.days, c.event, h)
    obs = {
        "X": np.vstack([c.x, c.query]),
        "M": np.vstack([c.missing, c.query_missing]),
        "y": t,
        "t": c.treatment,
        "event": d,
        "meta": {"outcome_type": "rmst"},
    }
    return h * _points(net, obs, len(t))


@torch.inference_mode()
def score_monitor(models, panel, index, prior):
    seed, n, ep = monitor_task(panel, index, prior)
    k = ep["meta"].get("outcome_type", "binary")
    if k not in ("binary", "continuous", "rmst"):
        raise ValueError("Unknown native endpoint")
    h = ep["meta"].get("horizon_days") if k == "rmst" else None
    info = {
        "panel": panel,
        "index": index,
        "seed": int(seed),
        "context": n,
        "p": ep["X"].shape[1],
        "kind": k,
        "horizon": h,
        "scale": float(evaluation_scale(k, ep["y"][:n])),
    }
    truth = np.column_stack((ep["true_y0"][n:], ep["true_y1"][n:])).astype(float)
    rows = {"truth": truth}
    if h:
        c = CurveInputs(
            ep["X"][:n],
            ep["t"][:n],
            ep["y"][:n].astype(float) * h,
            ep["event"][:n],
            ep["X"][n:],
            ep["M"][:n],
            ep["M"][n:],
        )
        info["risk"] = followup_support(c.checked(), np.asarray([h]))[0][:, 0].tolist()
    hints = sample_training_role_hints(
        ep["roles"], np.random.default_rng([seed, 0x4556414C]), prob=1.0
    )
    for name, net in models.items():
        for label, hh in (("", None), ("hints_", hints)):
            if label and (panel != "main" or hints is None):
                continue
            if k == "rmst" and name != "start":
                _, means = net.predict_means(c, hh)
                pred = means[..., ENDS.index(h)].double().cpu().numpy() / h
            else:
                pred = _points(net, ep, n, hh)
            rows[label + name] = pred
    return rows, info


@torch.inference_mode()
def score_case(models, case):
    h = case.meta["cutoff"]
    k = ENDS.index(h)
    data = limit_context(case.data, h).checked()
    at_risk = followup_support(data, np.asarray([h]))[0][:, 0]
    out = {
        "truth": case.means[..., k],
        "s": case.survival[..., k],
        "risk": at_risk,
        "landmarks": case.means[..., list(LANDMARK_IDX)],
        "s_landmarks": case.survival[..., list(LANDMARK_IDX)],
    }
    for name, net in models.items():
        if name == "start":
            # A frozen production prediction at exactly this cutoff. The
            # single-horizon model cannot estimate a trajectory in one call.
            out[name] = _scalar_at(net, data, h)
            continue
        raw = net(data).prediction
        if net.mode in CURVE_MODES:
            s, m = curve_values(raw)
            out["s_" + name] = s[..., k].cpu().numpy()
            out["s_landmarks_" + name] = s[..., list(LANDMARK_IDX)].cpu().numpy()
            if case.factual is not None:
                a, u, d = [torch.as_tensor(v, device=raw.device) for v in case.factual]
                out["nll_" + name] = observed_nll(raw, a, u, d).cpu().numpy()
        else:
            m = raw
        out[name] = m[..., k].cpu().numpy()
        out["landmarks_" + name] = m[..., list(LANDMARK_IDX)].cpu().numpy()
        if case.meta["panel"] == "timing":
            # Only the cutoff=180 record is the primary early comparison.
            # Later cutoffs independently test prefix invariance.
            out["early_" + name] = m[..., ENDS.index(180)].cpu().numpy()
    return out


def _write(path, values, metadata):
    if not all(np.isfinite(arr).all() for arr in values.values()):
        raise FloatingPointError(f"Nonfinite evaluation: {path.name}")
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as fp:
        np.savez_compressed(
            fp, **values, metadata=json.dumps(metadata, allow_nan=False)
        )
    tmp.replace(path)


def evaluate(args, group):
    models, prior, versions = load_fits(args)
    run = {
        "schema": "native_survival_evaluation_v2",
        "modes": list(MODES),
        "step": args.step,
        "initial_sha": versions["start"],
        "checkpoints": versions,
        "replicates": args.replicates,
        "sources": {
            k: digest(ROOT / k)
            for k in (
                "scripts/evaluate_joint_survival.py",
                "scripts/survival_curve_challenges.py",
            )
        },
        "sizes": {
            k: min(v, args.limit or v) for k, v in SIZES.items() if k in args.panels
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    record = args.out / "config.json"
    if group.primary:
        if record.exists() and json.loads(record.read_text()) != run:
            raise ValueError("Different evaluation already present")
        atomic_json(record, run)
    group.barrier()
    start = time.monotonic()
    for panel, count in run["sizes"].items():
        for i in range(group.rank, count, group.size):
            path = args.out / f"{panel}_{i:03d}.npz"
            if panel in MONITORS:
                data, meta = score_monitor(models, panel, i, prior)
            else:
                block = list(
                    library_cases(i, randomized=True)
                    if panel == "randomized"
                    else cases(panel, i)
                )
                rows = [score_case(models, c) for c in block]
                data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
                meta = [c.meta for c in block]
            _write(path, data, meta)
            if i % (group.size * 8) == 0:
                group.log(
                    "evaluating",
                    panel,
                    i,
                    "of",
                    count,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        group.barrier()
        group.log(
            "evaluated", panel, count, round(time.monotonic() - start, 1), flush=True
        )
    if group.primary:
        files = [f"{k}_{i:03d}.npz" for k, n in run["sizes"].items() for i in range(n)]
        atomic_json(
            args.out / "manifest.json",
            {"config": run, "records": {f: digest(args.out / f) for f in files}},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replicates", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--step", type=int, default=200)
    parser.add_argument("--panels", nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-memory", type=float, default=0.9)
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or len(set(args.replicates)) != len(
        args.replicates
    ):
        parser.error("Use a positive limit and unique replicate numbers")
    tr.disable_cudnn_attention()
    with training_session(args.device) as group:
        set_device(args.device, args.gpu_memory)
        evaluate(args, group)


if __name__ == "__main__":
    main()
