"""Score every predeclared case for each fit. Evaluation never updates weights."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_pfn_v5_pilot import evaluate
from scripts.pfn_v5_pilot import disable_cudnn_attention

from .panels import EXPECTED, evaluation_cases
from .run import LIBRARY, PARENT, V5_HASH, VARIANTS, digest_file, model_for


def fingerprint(data):
    digest = hashlib.sha256()
    for value in data:
        if value is None:
            digest.update(b"None")
        else:
            a = np.ascontiguousarray(value)
            digest.update(str((a.shape, a.dtype.str)).encode())
            digest.update(a.data)
    return digest.hexdigest()


def report_case(model, meta, data):
    measures = evaluate(model, meta, *data)
    measures["sha"] = fingerprint(data)
    if getattr(model, "use_bayes", False):
        measures.update({"pair_" + k: v for k, v in model.pair_diagnostics.items()})
    if getattr(model, "use_head", False):
        measures.update({"mean_" + k: v for k, v in model.mean_diagnostics.items()})
    return measures


def score(folder, seed, variant, device):
    start = time.monotonic()
    dest = folder / str(seed) / variant
    src = dest / "research.pt"
    if digest_file(LIBRARY) != V5_HASH:
        raise ValueError("library changed")
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    spec = ckpt["spec"]
    if spec["parent"] != PARENT or spec["variant"] != variant or spec["seed"] != seed:
        raise ValueError("wrong input model")
    m = model_for(ckpt, variant, device).eval()
    prior = dict(ckpt["prior"], library_path=LIBRARY, role_hint_prob=0.0)
    del ckpt
    out = dest / "evaluation.jsonl"
    partial = dest / "partial.jsonl"
    ident = dest / "evaluation.json"
    config = {
        "weights": digest_file(src),
        "panels": digest_file(Path(__file__).with_name("panels.py")),
        "evaluator": digest_file(__file__),
        "expected": EXPECTED,
    }
    if ident.exists() and json.loads(ident.read_text()) != config:
        raise ValueError(
            "changes to weights or evaluation code require a fresh directory"
        )
    ident.write_text(json.dumps(config, indent=2))
    if out.exists():
        print("complete", dest, flush=True)
        return
    # Completed lines can be reused after an interruption. A partial last
    # line is discarded. Recheck the input digests before continuing.
    previous = []
    if partial.exists():
        lines = partial.read_bytes().split(b"\n")
        previous = [json.loads(l) for l in lines[:-1]]
        if lines[-1]:
            partial.write_bytes(b"\n".join(lines[:-1]) + b"\n" if previous else b"")
    count = Counter()
    with partial.open("a") as f:
        for i, (meta, data) in enumerate(evaluation_cases(prior)):
            count[meta["split"]] += 1
            if i < len(previous):
                old = previous[i]
                if not (
                    all(meta[k] == old[k] for k in meta)
                    and old["sha"] == fingerprint(data)
                ):
                    raise ValueError("evaluation order or data changed")
                continue
            row = report_case(m, meta, data)
            f.write(json.dumps(row, default=lambda x: x.item(), allow_nan=False) + "\n")
            if i % 48 == 0 or i in (35, 659):
                f.flush()
                print(
                    "eval",
                    seed,
                    variant,
                    i + 1,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    if dict(count) != EXPECTED or len(previous) > sum(count.values()):
        raise ValueError(count)
    partial.replace(out)
    print("complete", dest, count, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("seed", type=int)
    cli.add_argument("variants", nargs="+", choices=VARIANTS)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    disable_cudnn_attention()
    torch.set_num_threads(1)
    for name in args.variants:
        score(args.folder, args.seed, name, args.device)
