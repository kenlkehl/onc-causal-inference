"""Generate an immutable shard of learned study examples.

All selection and computation that can reach the predictor is performed
in the model package. The training loss alone receives independent,
fully followed, randomized factual observations.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from oci.learned_study import evidence, rescreen, search

from . import training_data
from .confirm_models import digest


def stack(items):
    return {k: torch.stack([it[k] for it in items]).cpu() for k in items[0]}


def plan(a):
    return {
        "version": 2,
        "refine": a.refine,
        "parts": a.parts,
        "rows": a.rows,
        "query": a.query,
        "start": a.start,
        "max_width": a.max_width,
        "budget": asdict(search.DEFAULT),
        "implementation": {
            key.__name__: digest(Path(key.__file__))
            for key in (evidence, search, rescreen, training_data)
        },
    }


def example(a, index, source=None, *, held=False):
    trial = (
        training_data.make_episode(index, query=a.query)
        if source is None
        else source.draw(index, held=held)
    )
    if trial is None or trial.context.x.shape[1] > a.max_width:
        return None
    try:
        fit = evidence.prepare(trial.context, device=a.device, refine=a.refine)
    except evidence.Unsupported:
        return None
    label = evidence.randomized(fit, trial.assigned, trial.response)
    return fit.context, label


def generate(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.18)
    if (
        min(a.rows, a.query, a.max_width, a.parts, a.shards) < 1
        or not 0 <= a.part < a.parts
        or not 0 <= a.first < a.shards
    ):
        raise ValueError("invalid generation plan")
    cfg = plan(a)
    source = None
    if a.histories is not None:
        from .history_contexts import QUERY
        from .history_episodes import Source

        if a.query != QUERY or not 0 < a.valid < a.shards or a.max_width < 128:
            raise ValueError(
                "history episodes require 1024 responses, width 128 and a validation split"
            )
        source = Source(a.histories, a.root)
        cfg.update(history=source.meta, valid=a.valid)
    a.path.mkdir(exist_ok=True, parents=True)
    meta = a.path / f"setup_{a.part}.json"
    if meta.exists():
        if cfg != json.loads(meta.read_text()):
            raise ValueError("different training distribution or implementation")
    else:
        with meta.open("x") as f:
            f.write(json.dumps(cfg, sort_keys=True, indent=2) + "\n")
    base = a.start + a.part
    begin = time.monotonic()
    for block in range(a.shards):
        name = a.path / f"batch_{a.part}_{block}.pt"
        if name.exists():
            old = torch.load(name, weights_only=True, map_location="cpu")
            if old["begin"] != base or old["plan"] != cfg:
                raise ValueError("inconsistent shard sequence")
            base = old["stop"]
            continue
        if block < a.first:
            raise ValueError("missing preceding block")
        offset = base
        data = []
        while len(data) < a.rows:
            if base - offset > 100 * a.rows * a.parts:
                raise ValueError("too few supported contexts")
            out = example(a, base, source, held=block < a.valid)
            base += a.parts
            if out is not None:
                data.append(out)
        ctx = stack([x for x, _ in data])
        labels = stack([y for _, y in data])
        for tensors in (ctx, labels):
            if not all(torch.isfinite(x).all() for x in tensors.values()):
                raise ValueError("nonfinite moments")
            # Preserve FP32 diagonals and responses by leaving full
            # precision in the source. Store the complete working design.
        temp = name.with_suffix(".tmp")
        torch.save(
            {"begin": offset, "stop": base, "context": ctx, "label": labels, "plan": cfg}, temp
        )
        temp.replace(name)
        rate = round(time.monotonic() - begin, 1)
        print(
            a.part,
            block,
            len(data),
            offset,
            base,
            ctx["study"][:, :3].sum(0).int().tolist(),
            rate,
            "peak",
            round(torch.cuda.max_memory_allocated() / 1.0e9, 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--shards", type=int, default=32)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--start", type=int, default=9410621)
    p.add_argument("--max-width", type=int, default=128)
    p.add_argument("--query", type=int, default=1024)
    p.add_argument("--device", default="cuda")
    p.add_argument("--histories", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--valid", type=int, default=4)
    p.add_argument("--refine", action="store_true")
    generate(p.parse_args())
