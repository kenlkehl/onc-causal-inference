"""Rescore the earlier pilot on the fresh and structural cases for context.

All training other than the current comparison was completed before these
populations were generated. Use only the matching first training sequence.
Do not count these fits as additional replicates of the factorial comparison.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.pfn_v5_pilot import PilotPFN, disable_cudnn_attention

from .analyze import COHORT, MOMENTS, compare, read, validate_moments, write
from .evaluate import report_case
from .panels import new_panels
from .run import LIBRARY, PARENT, SEEDS, digest_file

REFERENCE = {
    "start": PARENT,
    "v4": "cac2b0ac480ae8ba1915523dc7b271b8d66508bda4d832a47daaee3e716f034c",
    "gate": "02202a96eb19d8580ad2959a059077e18a5d378810fd53ba4de0aac2932399ce",
    "mean": "8b9b74c7392c77df37b2d18876c862194b326a9d9b3a47341480b319c1a03f30",
    "both": "6b8bb7be824ded87e99637afb7462bc48bd81878d4ba072ee9bb42e381fcb65b",
}


def score(root, checkpoint, archive, name, device):
    src = checkpoint if name == "start" else archive / name / "pilot.pt"
    if digest_file(src) != REFERENCE[name]:
        raise ValueError(f"wrong reference {src}")
    out = root / "previous" / (name + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    m = PilotPFN.from_checkpoint(ckpt, device).eval()
    m.variant = name
    prior = dict(ckpt["prior"], library_path=LIBRARY, role_hint_prob=0.0)
    del ckpt
    check = read(root / str(SEEDS[0]) / "base" / "evaluation.jsonl")[660:]
    tmp = out.with_suffix(".tmp")
    with tmp.open("w") as f:
        for i, ((meta, data), r) in enumerate(
            zip(new_panels(prior), check, strict=True)
        ):
            row = report_case(
                m,
                dict(
                    meta,
                    split="structural" if meta["panel"] == "structural" else "fresh",
                ),
                data,
            )
            if any(row.get(k) != r.get(k) for k in COHORT):
                raise ValueError("unpaired reference case")
            f.write(json.dumps(row, default=lambda x: x.item(), allow_nan=False) + "\n")
            if i % 100 == 0:
                print(name, i, flush=True)
    tmp.replace(out)


def summarize(root):
    out = root / "previous"
    cases = {}
    for v in ("base", "mse", "head", "bayes", "all"):
        cases[v] = read(root / str(SEEDS[0]) / v / "evaluation.jsonl")[660:]
    for name in REFERENCE:
        cases[name] = read(out / (name + ".jsonl"))
    arrays = []
    for v, rows in cases.items():
        if len(rows) != 1128 or any(
            any(r.get(k) != s.get(k) for k in (*COHORT, "var", "ate"))
            for r, s in zip(rows, cases["base"], strict=True)
        ):
            raise ValueError(f"unpaired case or labels {v}")
        m = np.array([[r[k] for k in MOMENTS] for r in rows])
        validate_moments(m)
        arrays.append(np.column_stack([m, (m[:, 3] - m[:, 4]) ** 2, m[:, 4] ** 2]))
    stats = np.asarray(arrays)[None]
    diag = np.full((*stats.shape[:3], 7), np.nan)
    results = compare(cases["base"], stats, diag, SEEDS[:1], list(cases), 5000)
    for item in ("summary", "paired"):
        write(out / (item + ".csv"), results[item])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("names", nargs="+", choices=[*REFERENCE, "summary"])
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    disable_cudnn_attention()
    torch.set_num_threads(1)
    for variant in args.names:
        if variant == "summary":
            summarize(args.root)
        else:
            score(args.root, args.checkpoint, args.archive, variant, args.device)
