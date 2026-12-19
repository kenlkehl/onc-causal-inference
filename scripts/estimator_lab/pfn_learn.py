"""Fit text-only readers on auxiliary patient variation in single-arm outcomes."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from oci.learned_axes.reader import held_risk, loss
from oci.note_learning.relative import packs
from oci.representation_lab import mapped, readers
from oci.representation_lab.streams import Store, read_shards

from .confirm_models import digest
from .raw_histories import split
from .sequence_trials import digest as people
from .series_fit import partitions


def population(a):
    groups = split(a.root, "auxiliary")
    ids, site, r, tr, va = partitions(groups)
    with np.load(a.labels, allow_pickle=False) as f:
        spec = json.loads(str(f["info"]))
        if (
            spec["partitions"] != people(np.r_[tr, va, site])
            or not 1 <= a.targets <= spec["rank"]
        ):
            raise ValueError("wrong patient order or number of tasks")
        y = f["labels"][:, : a.targets].copy()
    if y.shape != (len(ids), a.targets) or not np.isfinite(y).all():
        raise ValueError("invalid supervision")
    for k, idx in (("train", tr), ("valid", va), ("ref", r)):
        if spec[k + "_sha"] != people(ids[idx]):
            raise ValueError("unpaired task observations")
    a_pos = np.argsort(ids)
    stores = []
    use_map = getattr(a, "mapped", False)
    shards = mapped.panels if use_map else read_shards
    source = {}
    for j, (key, expected) in enumerate(groups):
        if j >= a.sites:
            break
        folder = a.cache / "auxiliary" / key
        with np.load(a.raw / "auxiliary" / key / "records.npz") as f:
            rows = f["patients"]
        np.testing.assert_array_equal(np.sort(rows), expected)
        stores.extend(shards(folder, rows, "auxiliary", stride=a.stride))
        with np.load(folder / "000000.npz") as f:
            source[key] = json.loads(str(f["identity"]))
        if (
            digest(a.raw / "auxiliary" / key / "records.npz") != source[key]["notes"]
            or digest(a.raw / "auxiliary" / key / "tokens.bin") != source[key]["tokens"]
        ):
            raise ValueError("different auxiliary histories")
    if (
        len(
            {(v["code"], v["codec"], v["encoder"], v["vocab"]) for v in source.values()}
        )
        != 1
    ):
        raise ValueError("inconsistent embedding models")
    study = mapped.stack(stores) if use_map else Store.concatenate(stores)
    index = a_pos[np.searchsorted(ids[a_pos], study.rows)]
    np.testing.assert_array_equal(ids[index], study.rows)
    ref = np.isin(index, r)
    train = np.flatnonzero(np.isin(index, tr))
    valid = np.flatnonzero(np.isin(index, va))
    if (
        len(train) + len(valid) + ref.sum() != len(index)
        or min(len(train), len(valid)) < 3
        or ref.sum() < 2
    ):
        raise ValueError("need a large enough panel")
    info = {
        "targets": digest(a.labels),
        "trials": spec["trials"],
        "records": source,
        "order": people(study.rows),
        "train": people(study.rows[train]),
        "valid": people(study.rows[valid]),
        "stride": a.stride,
        "sites": a.sites,
    }
    return info, study, train, valid, site[index], ref, y[index]


@torch.no_grad()
def read(net, store, ids, batch, device):
    net.eval()
    return torch.cat(
        [
            net(store.batch(ids[i : i + batch], device)).float()
            for i in range(0, len(ids), batch)
        ]
    )


def fit(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_per_process_memory_fraction(0.36)
    spec, store, tr, va, site, _, target = population(a)
    print(
        "loaded",
        store.rows.shape,
        len(tr),
        len(va),
        len(store.anchors),
        len(store.chunks),
        round(time.monotonic() - start, 1),
        flush=True,
    )
    cfg = readers.Config(a.kind, targets=a.targets)
    net = readers.Model(cfg).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": net.reader.parameters(), "lr": a.lr},
            {"params": net.head.parameters(), "lr": a.lr * 2},
        ],
        betas=(0.9, 0.98),
        weight_decay=0.04,
        fused=cuda,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, a.epochs, eta_min=0.1 * a.lr
    )
    a.out.mkdir(exist_ok=False, parents=True)
    y = torch.as_tensor(target, device=device, dtype=torch.float32)
    best = float("inf")
    chosen = -1
    config = {
        "config": asdict(cfg),
        "spec": spec,
        "seed": a.seed,
        "lr": a.lr,
        "epochs": a.epochs,
        "patience": a.patience,
        "batch": a.batch,
        "mixed": a.bf16,
        "code": {
            f.name: digest(f)
            for f in (
                Path(__file__),
                Path(readers.__file__),
                Path(mapped.__file__),
                Path(readers.__file__).with_name("streams.py"),
            )
        },
    }
    for epoch in range(a.epochs + 1):
        train = 0.0
        if epoch:
            net.train()
            total = torch.zeros((), device=device)
            examples = 0
            for j, idx in enumerate(packs(tr, site, a.batch, seed=a.seed + epoch)):
                pack = store.batch(idx, device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=cuda and a.bf16
                ):
                    pred = net(pack)
                risk = loss(pred, y[idx]).mean()
                risk.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 0.3, error_if_nonfinite=True
                )
                opt.step()
                total += risk.detach() * len(idx)
                examples += len(idx)
                if not j or (j + 1) % 100 == 0:
                    print(
                        epoch,
                        j + 1,
                        examples,
                        round(float(total) / examples, 5),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            if examples != len(tr):
                raise ValueError("missing auxiliary patients")
            train = float(total) / examples
            schedule.step()
        pred = read(net, store, va, a.batch, device)
        metrics = held_risk(pred, y[va], torch.as_tensor(site[va], device=device))
        score = float(metrics.mean())
        line = json.dumps(
            {
                "epoch": epoch,
                "train": train,
                "score": score,
                "bands": [round(float(v.mean()), 5) for v in metrics.split(16)],
                "elapsed": round(time.monotonic() - start, 1),
            },
            allow_nan=False,
        )
        print(line, flush=True)
        with (a.out / "scores.jsonl").open("a") as f:
            f.write(line + "\n")
        if score < best:
            chosen = epoch
            best = score
            tmp = a.out / "saving"
            torch.save(
                {
                    "weights": net.state_dict(),
                    "info": config,
                    "epoch": epoch,
                    "risk": best,
                },
                tmp,
            )
            tmp.replace(a.out / "best.pt")
        elif epoch - chosen >= a.patience:
            break
    print("best", chosen, best, flush=True)


def arguments(p):
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--labels", type=Path, default=Path("lab/chart_tasks/canonical.npz"))
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--device", default="cuda")
    p.add_argument("--targets", type=int, default=96)
    p.add_argument("--sites", type=int, choices=range(1, 22), default=21)
    p.add_argument(
        "--mapped",
        action="store_true",
        help="map uncompressed float16 embeddings directly from the local cache",
    )
    p.add_argument("--stride", type=int, default=4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    arguments(p)
    p.add_argument("kind", choices=["pfn", "masked", "moments"])
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=913071)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--bf16", action="store_true")
    a = p.parse_args()
    if min(a.epochs, a.patience, a.stride) < 1 or a.batch < 3 or not 0 < a.lr < 0.1:
        p.error("invalid training schedule")
    fit(a)
