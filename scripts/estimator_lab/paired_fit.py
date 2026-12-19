"""Learn patient features solely by matching the text and numeric streams."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.full_text import Architecture, batches
from oci.paired_records import spectrum
from oci.trajectory_learning.encoder import Config

from . import paired_histories as source
from .confirm_models import digest


@torch.no_grad()
def validate(model, data, a):
    model.eval()
    ids = []
    text, series = [], []
    for ix in batches(data.held, data.text.sizes(a.length), patients=a.batch, tiles=a.tiles):
        inputs = data.batch(ix, a.length)
        with torch.autocast(data.text.device.type, dtype=torch.bfloat16, enabled=data.text.cache):
            f, g = model(*inputs, limit=a.tiles)
        text.append(f)
        series.append(g)
        ids.append(ix)
    f, g = torch.cat(text), torch.cat(series)
    order = np.concatenate(ids)
    np.testing.assert_array_equal(np.sort(order), np.sort(data.held))
    sites = data.site[order]
    splits = []
    for k in np.unique(sites):
        rows = torch.as_tensor(np.flatnonzero(sites == k), device=f.device)
        score = spectrum.criterion(f[rows], g[rows], a.penalty)
        splits.append(score * len(rows))
    return torch.stack(splits).sum(0) / len(order)


def save(model, data, a, epoch, metrics):
    payload = {
        "format": "paired_histories_v1",
        "tokenizer": data.meta["tokenizer"],
        "config": asdict(model.reader.config),
        "timing": asdict(model.series.cfg),
        "scale": asdict(data.scale),
        "rank": model.k,
        "epoch": epoch,
        "params": {k: w.detach().cpu() for k, w in model.state_dict().items()},
    }
    tmp = a.out / "best.tmp"
    torch.save(payload, tmp)
    tmp.replace(a.out / "best.pt")
    controls = {k: v for k, v in vars(a).items() if not isinstance(v, Path)}
    meta = dict(
        **data.meta,
        score=metrics,
        config=payload["config"],
        epoch=epoch,
        controls=controls,
        sha=digest(a.out / "best.pt"),
        code={
            p.name: digest(p)
            for p in [Path(__file__), Path(source.__file__), Path(spectrum.__file__)]
        },
    )
    (a.out / "best.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


def run(a):
    start = time.monotonic()
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    cuda = torch.device(a.device).type == "cuda"
    if cuda:
        torch.cuda.set_per_process_memory_fraction(a.memory)
    a.out.mkdir(exist_ok=False, parents=True)
    data = source.build(a)
    text = Architecture(data.meta["vocab"], a.dim, a.width, 0.0)
    timing = Config(len(data.scale.keys), 1, width=a.width, dropout=a.dropout)
    model = spectrum.Paired(text, timing, a.rank).to(a.device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.035, fused=cuda
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=a.lr * 0.08)
    best = float("inf")
    chosen = 0
    print(
        {k: v for k, v in data.meta.items() if k != "series"},
        round(time.monotonic() - start, 1),
        flush=True,
    )
    for epoch in range(a.epochs + 1):
        train = None
        if epoch:
            model.train()
            seen = 0
            total = torch.zeros(3, device=a.device)
            t = time.monotonic()
            count = 0
            groups = spectrum.indices(data.train, data.site, a.batch, seed=a.seed + epoch)
            for j, ix in enumerate(groups):
                batch = data.batch(ix, a.length)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(data.text.device.type, dtype=torch.bfloat16, enabled=cuda):
                    f, g = model(*batch, limit=a.tiles)
                parts = spectrum.criterion(f, g, a.penalty)
                parts.sum().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                seen += len(ix)
                count += len(batch[0].tokens) * a.length
                total += parts.detach() * len(ix)
                if not j or (j + 1) % a.log == 0:
                    st = total.cpu().numpy() / seen
                    if not np.isfinite(st).all():
                        raise ArithmeticError("nonfinite training loss")
                    print(
                        epoch,
                        j + 1,
                        seen,
                        round(float(st.sum()), 5),
                        st.round(5),
                        round(count / 1e3 / (time.monotonic() - t), 1),
                        flush=True,
                    )
            train = (total / seen).cpu().tolist()
            schedule.step()
        held = validate(model, data, a).cpu().tolist()
        row = {
            "epoch": epoch,
            "training": train,
            "validation": held,
            "loss": sum(held),
            "sec": round(time.monotonic() - start, 1),
        }
        print("validation", epoch, round(sum(held), 6), np.round(held, 5), row["sec"], flush=True)
        with (a.out / "scores.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        if row["loss"] < best:
            chosen, best = epoch, row["loss"]
            save(model, data, a, epoch, held)
        elif epoch - chosen >= a.patience:
            break
    print("selected", chosen, round(best, 6), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--device", default="cuda")
    for key, i in {
        "log": 250,
        "epochs": 24,
        "batch": 36,
        "rank": 64,
        "dim": 48,
        "width": 128,
        "length": 128,
        "seed": 6771932,
        "patience": 5,
        "tiles": 6144,
    }.items():
        p.add_argument("--" + key, type=int, default=i)
    for key, x in {"penalty": 0.05, "lr": 0.0012, "dropout": 0.08, "memory": 0.42}.items():
        p.add_argument("--" + key, type=float, default=x)
    run(p.parse_args())
