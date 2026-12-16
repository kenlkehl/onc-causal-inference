"""Encode synthetic studies once for all survival pilot arms.

Run from the repository root with python -m scripts.prepare_survival_curves.
A partial block is never read. Changing the encoder, source law, library or
backbone invalidates an existing cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.tabular_pfn.model import SparseTabularCausalPFN
from oci.tabular_pfn.presets import ROUND01_LIBRARY
from oci.tabular_pfn.survival_curve import (
    ENDS,
    LANDMARKS,
    N_INPUTS,
    PILOT_SCHEMA,
    encode_study,
    followup_support,
)
from scripts.survival_curve_data import MAX_STUDIES, N_QUERY, episode_seed, make_episode

CHUNK = 32
ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "oci/tabular_pfn/survival_curve.py",
    "scripts/survival_curve_data.py",
    "oci/tabular_pfn/program_prior.py",
    "oci/tabular_pfn/model.py",
    "oci/tabular_pfn/ridge.py",
    "oci/tabular_pfn/prior.py",
    "oci/tabular_pfn/presets.py",
    "causal_programs/rmst.py",
    ROUND01_LIBRARY,
)
ARRAYS = (
    "features",
    "treatment",
    "days",
    "event",
    "survival",
    "rmst",
    "at_risk",
    "support",
)


def digest(path: Path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def atomic_json(path: Path, data):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def set_device(device: str, gpu_memory: float):
    torch.set_num_threads(1)
    if torch.device(device).type == "cuda":
        if not 0 < gpu_memory <= 1:
            raise ValueError("Invalid GPU memory fraction")
        torch.cuda.set_per_process_memory_fraction(
            float(gpu_memory), device=torch.device(device).index
        )


def load_backbone(path: Path, device: str):
    # Input must be a trusted project checkpoint, including its optimizer metadata.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    prior = ckpt["prior"]
    if (
        prior.get("survival_estimand") != "rmst"
        or prior.get("continuous_outcome_prob", 0.0) <= 0
    ):
        raise ValueError("Expected a mixed binary, continuous and RMST checkpoint")
    model = SparseTabularCausalPFN.from_checkpoint(ckpt, device).eval()
    return model.requires_grad_(False)


def provenance(backbone_sha: str):
    return {
        "schema": PILOT_SCHEMA,
        "ends": list(ENDS),
        "landmarks": list(LANDMARKS),
        "n_query": N_QUERY,
        "n_inputs": N_INPUTS,
        "chunk_size": CHUNK,
        "backbone_sha256": backbone_sha,
        "sources": {f: digest(ROOT / f) for f in SOURCES},
    }


def _encode(model, episode):
    features = encode_study(model, episode.observed)
    at_risk, _ = followup_support(episode.observed, np.asarray(LANDMARKS))
    return (
        features,
        episode.query_t,
        episode.query_days,
        episode.query_event,
        episode.survival,
        episode.restricted,
        at_risk,
        followup_support(episode.observed, np.asarray(ENDS))[0].min(0) > 0,
    )


def validate_split(split, n):
    if split not in MAX_STUDIES or not 0 < n <= MAX_STUDIES[split]:
        raise ValueError("Invalid split or study count")


def check_block(base, entry, split, first, end):
    name = f"{first:05d}.npz"
    path = base / name
    if entry["file"] != name or digest(path) != entry["sha256"]:
        raise ValueError(f"Corrupted curve pilot file {path}")
    if [meta["seed"] for meta in entry["studies"]] != [
        episode_seed(split, i) for i in range(first, end)
    ]:
        raise ValueError("Wrong seed sequence")
    return path


def prepare(model, output: Path, backbone_sha256: str, split: str, n: int):
    validate_split(split, n)
    base = output / split
    base.mkdir(exist_ok=True, parents=True)
    config = {
        **provenance(backbone_sha256),
        "split": split,
        "studies": n,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": next(model.parameters()).device.type,
    }
    manifest = base / "manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text())
        if data["config"] != config:
            raise ValueError(
                "Existing cache configuration differs. Choose a fresh output directory"
            )
    else:
        data = {"config": config, "blocks": []}
        atomic_json(manifest, data)
    start = time.monotonic()
    for i, first in enumerate(range(0, n, CHUNK)):
        end = min(first + CHUNK, n)
        if i < len(data["blocks"]):
            check_block(base, data["blocks"][i], split, first, end)
            continue
        rows = []
        metas = []
        for index in range(first, end):
            ep = make_episode(split, index)
            rows.append(_encode(model, ep))
            metas.append(ep.meta)
        arrays = {
            k: np.asarray(v, dtype=bool if k == "support" else np.float32)
            for k, v in zip(ARRAYS, zip(*rows, strict=True), strict=True)
        }
        if not all(np.isfinite(x).all() for x in arrays.values()):
            raise FloatingPointError("Non-finite study")
        path = base / f"{first:05d}.npz"
        temp = path.with_suffix(".partial")
        with temp.open("wb") as fp:
            np.savez(fp, **arrays)
        temp.replace(path)
        data["blocks"].append(
            {"file": path.name, "sha256": digest(path), "studies": metas}
        )
        atomic_json(manifest, data)
        print(
            split,
            end,
            "of",
            n,
            "elapsed",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    return data


def read_split(output: Path, split: str, count: int | None = None):
    """Load a verified split. A prefix may be requested for development only."""
    base = output / split
    data = json.loads((base / "manifest.json").read_text())
    cfg = data["config"]
    expected = provenance(cfg["backbone_sha256"])
    n = cfg["studies"]
    validate_split(split, n)
    if cfg["split"] != split or any(cfg[k] != v for k, v in expected.items()):
        raise ValueError("Incompatible curve data")
    if count is None:
        count = n
    if not 0 < count <= n or (count < n and split != "train"):
        raise ValueError("Invalid curve data prefix")
    parts = []
    for i, first in enumerate(range(0, count, CHUNK)):
        if i >= len(data["blocks"]):
            raise ValueError(f"Incomplete {split} data")
        item = data["blocks"][i]
        path = check_block(base, item, split, first, min(n, first + CHUNK))
        with np.load(path, allow_pickle=False) as part:
            parts.append({k: part[k] for k in ARRAYS})
    arrays = {k: np.concatenate([p[k] for p in parts])[:count] for k in ARRAYS}
    if arrays["features"].shape != (count, N_QUERY, 2, len(ENDS), N_INPUTS):
        raise ValueError("Invalid encoded shape")
    studies = [meta for b in data["blocks"] for meta in b["studies"]][:count]
    fingerprint = hashlib.sha256(
        json.dumps(
            [b["sha256"] for b in data["blocks"][: len(parts)]], sort_keys=True
        ).encode()
    ).hexdigest()
    return arrays, studies, {**cfg, "studies": count, "data_sha256": fingerprint}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, default=4096)
    p.add_argument("--dev", type=int, default=50)
    p.add_argument("--device", default="cpu")
    p.add_argument("--gpu-memory", type=float, default=0.12)
    args = p.parse_args()
    set_device(args.device, args.gpu_memory)
    sha = digest(args.backbone)
    model = load_backbone(args.backbone, args.device)
    print("Loaded", sha[:16], args.device, flush=True)
    for split, n in (("dev", args.dev), ("train", args.train)):
        prepare(model, args.out, sha, split, n)
    if torch.device(args.device).type == "cuda":
        print("Peak MiB", round(torch.cuda.max_memory_allocated() / 1024**2))


if __name__ == "__main__":
    main()
