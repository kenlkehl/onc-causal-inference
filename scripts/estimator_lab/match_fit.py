"""Learn which numbers match dated, unnamed channels in paired clinical records.

Use only the pretreatment training records and patient-level split. No
outcomes, simulator state, disease definitions or roles are read.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import pairing
from oci.representation_lab.streams import read_shards
from oci.trajectory_learning.observations import Records

from .confirm_models import digest
from .raw_histories import split
from .sequence_trials import digest as people
from .series_fit import partitions


def training(a, start):
    groups = split(a.root, "auxiliary")
    ids, _, _, train, valid = partitions(groups)
    sel = np.zeros(len(ids), np.int8)
    sel[train] = 1
    sel[valid] = 2
    groups = groups[: a.sites]
    records = []
    settings = {}
    masks = []
    pieces = []
    offset = 0
    for key, expected in groups:
        side = a.series / (key + ".npz")
        folder = a.cache / "auxiliary" / key
        with np.load(folder / "000000.npz") as f:
            meta = json.loads(str(f["identity"]))
        if meta["group"] != "auxiliary":
            raise ValueError("must use auxiliary histories")
        raw = a.raw / "auxiliary" / key
        with np.load(raw / "records.npz") as f:
            rows = f["patients"]
        np.testing.assert_array_equal(np.sort(rows), expected)
        if (
            digest(raw / "records.npz") != meta["notes"]
            or digest(raw / "tokens.bin") != meta["tokens"]
        ):
            raise ValueError("different note records")
        settings[key] = {"words": meta, "side": digest(side)}
        use = np.arange(len(rows)) // 64 % a.stride == 0
        chosen = np.isin(expected, rows[use])
        partition = sel[offset : offset + len(expected)]
        records.append(Records.load(side, expected))
        masks.append(chosen & (partition == 1))
        pieces.append((expected, partition, folder, rows))
        offset += len(expected)
    if (
        len(
            {
                (v["words"]["encoder"], v["words"]["codec"], v["words"]["code"])
                for v in settings.values()
            }
        )
        != 1
    ):
        raise ValueError("different text models")
    channels = pairing.candidate_channels(records, masks, min_people=a.min_people)
    print("channels", len(channels), round(time.monotonic() - start, 2), flush=True)
    anchors = []
    tags = []
    members = []
    selected = [[], []]
    for ref, (expected, partition, folder, rows) in zip(records, pieces, strict=True):
        for block in read_shards(folder, rows, "auxiliary", stride=a.stride):
            flags = pairing.match(block, ref, expected, channels)
            part = partition[np.searchsorted(expected, block.rows)]
            for j in (1, 2):
                selected[j - 1].append(block.rows[part == j])
            partition_code = np.repeat(part, np.diff(block.mention_ptr[block.patient]))
            anchors.append(block.anchors)
            tags.append(flags)
            members.append(partition_code)
        print(
            folder.name,
            sum(map(len, tags)),
            round(time.monotonic() - start, 2),
            flush=True,
        )
    selected = [np.concatenate(v) for v in selected]
    if (
        np.intersect1d(*selected).size
        or np.any(~np.isin(selected[0], ids[train]))
        or np.any(~np.isin(selected[1], ids[valid]))
    ):
        raise ValueError("incompatible splits")
    meta = {
        "sources": settings,
        "train": people(selected[0]),
        "train_n": len(selected[0]),
        "valid": people(selected[1]),
        "valid_n": len(selected[1]),
        "code": digest(Path(__file__)),
        "tagger": digest(Path(pairing.__file__)),
        "seed": a.seed,
        "stride": a.stride,
        "min_people": a.min_people,
        "epochs": a.epochs,
        "batch": a.batch,
    }
    return (
        channels,
        np.concatenate(anchors),
        np.concatenate(tags),
        np.concatenate(members),
        meta,
    )


@torch.no_grad()
def check(net, anchors, flags, ids):
    net.eval()
    loss = []
    result = []
    categories = []
    for ix in ids.split(16384):
        score = net(anchors[ix])
        group = flags[ix]
        loss.append(pairing.partial_loss(score, group))
        p, c = score.softmax(1).max(1)
        hit = ((1 << c) & group) != 0
        reason = (c > 0) & (p >= 0.8)
        result.append(torch.stack((group > 1, hit, reason, hit & reason), dim=1))
        categories.append(c[reason & hit])
    total, correct, issued, matched = torch.cat(result).sum(0).cpu().tolist()
    return {
        "loss": float(torch.cat(loss).mean()),
        "eligible": total,
        "correct": correct / len(ids),
        "precision": matched / max(1, issued),
        "recall": matched / max(1, total),
        "tagged": issued,
        "classes": len(torch.cat(categories).unique()),
    }


def fit(a):
    start = time.monotonic()
    device = torch.device(a.device)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.35)
    tags, anchor, flag, code, meta = training(a, start)
    x = torch.as_tensor(anchor, device=device)
    allowed = torch.as_tensor(flag, device=device)
    tr, va = [torch.as_tensor(np.flatnonzero(code == j), device=device) for j in (1, 2)]
    if min(len(tr), len(va)) < 1:
        raise ValueError("invalid split")
    a.output.mkdir(parents=True, exist_ok=False)
    net = pairing.Tagger(tags).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, a.epochs, eta_min=0.0002
    )
    best = np.inf
    for epoch in range(a.epochs):
        net.train()
        for ix in tr[torch.randperm(len(tr), device=device)].split(a.batch):
            loss = pairing.partial_loss(net(x[ix]), allowed[ix]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        stats = check(net, x, allowed, va)
        schedule.step()
        line = json.dumps(
            {"epoch": epoch + 1, **stats, "time": round(time.monotonic() - start, 2)},
            allow_nan=False,
        )
        with (a.output / "log.jsonl").open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)
        if stats["loss"] < best:
            best = stats["loss"]
            tmp = a.output / "temp.pt"
            torch.save(
                {
                    "labels": tags,
                    "width": net.width,
                    "state": net.state_dict(),
                    "meta": meta,
                    "epoch": epoch + 1,
                    "valid": stats,
                },
                tmp,
            )
            tmp.replace(a.output / "tagger.pt")
    (a.output / "training.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/auxiliary"))
    p.add_argument("--sites", type=int, default=9, choices=range(1, 22))
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--min-people", type=int, default=250)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=481974)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=8192)
    a = p.parse_args()
    if min(a.min_people, a.stride, a.batch, a.epochs) < 1:
        p.error("invalid training setup")
    fit(a)
