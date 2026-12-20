"""Simulate historical logging noise and fit three matched measurement classifiers.

The only observations downstream of the intervention are the altered structured
record and the original pre-index history. No treatment data are loaded.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.representation_lab import pairing
from oci.representation_lab import window_evidence as evidence
from oci.representation_lab.streams import read_shards
from oci.trajectory_learning.observations import Records

from .confirm_models import digest
from .raw_histories import split
from .sequence_trials import digest as people
from .series_fit import partitions


@dataclass(frozen=True)
class Noise:
    missing: float = 0.25
    early: int = 7
    error: float = 0.014
    scale: float = 0.01

    def __post_init__(self):
        if not (
            0 <= self.missing < 1
            and isinstance(self.early, int)
            and self.early >= 0
            and 0 <= self.error < 1
            and 0 < self.scale <= 1
        ):
            raise ValueError("invalid intervention")


DEFAULT_NOISE = Noise()


def alter(source, rng, spec=DEFAULT_NOISE):
    """Readings disappear, precede the note or use a different stored precision."""
    keep = rng.random(len(source.row)) >= spec.missing
    day = source.day[keep] - rng.integers(0, spec.early + 1, int(keep.sum()))
    x = source.value[keep].astype(float)
    mag = np.maximum(1.0, np.abs(x))
    noisy = x + rng.uniform(-spec.error, spec.error, len(x)) * mag
    step = 10.0 ** np.floor(np.log10(mag)) * spec.scale
    saved = np.rint(noisy / step) * step
    return Records(
        source.n,
        source.keys,
        source.row[keep],
        source.channel[keep],
        day.astype(np.float32),
        saved.astype(np.float32),
    )


def panel(a):
    groups = split(a.root, "auxiliary")
    ids, _, _, train, valid = partitions(groups)
    split_code = np.zeros(len(ids), dtype=np.int8)
    split_code[train] = 1
    split_code[valid] = 2
    offset = 0
    sites = []
    sources = {}
    for i, (key, patients) in enumerate(groups[: a.sites]):
        folder = a.cache / "auxiliary" / key
        raw = a.raw / "auxiliary" / key
        source = a.series / (key + ".npz")
        with np.load(raw / "records.npz", allow_pickle=False) as f:
            rows = f["patients"]
        with np.load(folder / "000000.npz", allow_pickle=False) as f:
            meta = json.loads(str(f["identity"]))
        np.testing.assert_array_equal(np.sort(rows), patients)
        np.testing.assert_array_equal(ids[offset : offset + len(patients)], patients)
        if (
            meta["group"] != "auxiliary"
            or digest(raw / "records.npz") != meta["notes"]
            or digest(raw / "tokens.bin") != meta["tokens"]
        ):
            raise ValueError("different auxiliary histories")
        subset = np.isin(patients, rows[np.arange(len(rows)) // 64 % a.stride == 0])
        code = split_code[offset : offset + len(patients)] * subset
        disk = Records.load(source, patients)
        changed = (
            disk if a.complete else alter(disk, np.random.default_rng([28062026, i]))
        )
        sites.append((folder, rows, patients, code, changed))
        sources[key] = {
            "words": meta,
            "side": digest(source),
            "available": len(changed.day),
            "original": len(disk.day),
        }
        offset += len(patients)
    if (
        len(
            {
                (v["words"]["encoder"], v["words"]["codec"], v["words"]["code"])
                for v in sources.values()
            }
        )
        != 1
    ):
        raise ValueError("different language models")
    channels = pairing.candidate_channels(
        [x[-1] for x in sites], [x[3] == 1 for x in sites], a.min_people
    )
    data = []
    visited = [[], []]
    for folder, rows, patients, code, obs in sites:
        dist = evidence.cdf(obs, code == 1, channels)
        for block in read_shards(folder, rows, "auxiliary", stride=a.stride):
            # Only the modified records are visible to either matching method.
            part = code[np.searchsorted(patients, block.rows)]
            for k in (1, 2):
                visited[k - 1].append(block.rows[part == k])
            ex, hit, bg = evidence.paired(
                block, obs, patients, channels, dist, evidence.Window()
            )
            tag = np.repeat(part, np.diff(block.mention_ptr[block.patient]))
            data.append((block.anchors, tag, ex, hit, bg))
        print("read", folder.name, sum(len(x[1]) for x in data), flush=True)
    left, right = map(np.concatenate, visited)
    if len(np.unique(np.r_[left, right])) != len(left) + len(right) or not (
        np.isin(left, ids[train]).all() and np.isin(right, ids[valid]).all()
    ):
        raise ValueError("duplicate or overlapping patient groups")
    info = {
        "sources": sources,
        "train": people(left),
        "valid": people(right),
        "train_n": len(left),
        "valid_n": len(right),
        "script": digest(Path(__file__)),
        "tagger": digest(Path(pairing.__file__)),
        "evidence": digest(Path(evidence.__file__)),
        "seed": a.seed,
        "stride": a.stride,
        "min_people": a.min_people,
        "epochs": a.epochs,
        "batch": a.batch,
        "intervention": None if a.complete else vars(Noise()),
        "window": vars(evidence.Window()),
    }
    return channels, tuple(np.concatenate(x) for x in zip(*data, strict=True)), info


def fit_one(a, method, channels, data, info, start):
    x, split_id, exact, window, background = data
    device = x.device
    torch.manual_seed(a.seed)
    model = pairing.Tagger(channels).to(device)
    tr, va = [torch.nonzero(split_id == j, as_tuple=True)[0] for j in (1, 2)]
    if min(len(tr), len(va)) < 1:
        raise ValueError("need both training and validation patients")
    if method not in evidence.METHODS:
        raise ValueError("unknown matching procedure")
    allowed = exact if method in ("exact", "sparse") else window

    def loss(ix):
        logits = model(x[ix])
        if method == "sparse":
            # A log-score control, for matches too rare to clear 50%.
            match = allowed[ix].bool()
            possible = torch.cat((~match.any(1, keepdim=True), match), dim=1)
            return -torch.logsumexp(
                logits.log_softmax(1).masked_fill(~possible, -torch.inf), 1
            )
        scores = logits.softmax(dim=1)[:, 1:]
        chance = background[ix] if method == "excess" else torch.zeros_like(scores)
        return evidence.objective(scores, allowed[ix].float(), chance)

    folder = a.output / method
    last = folder / "tagger.pt"
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if (
            saved["meta"] != {**info, "method": method}
            or tuple(saved["labels"]) != channels
        ):
            raise ValueError("different classifier or study")
        print("already complete", method, flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, a.epochs, eta_min=0.0002
    )
    best = np.inf
    entries = []
    for epoch in range(a.epochs):
        model.train()
        for ix in tr[torch.randperm(len(tr), device=device)].split(a.batch):
            result = loss(ix).mean()
            optimizer.zero_grad(set_to_none=True)
            result.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = float(
                torch.cat([loss(ix) for ix in va.split(a.batch)]).mean().cpu()
            )
        if not np.isfinite(score):
            raise ValueError("validation failed")
        entries.append({"epoch": epoch + 1, "loss": score})
        if score < best:
            best = score
            torch.save(
                {
                    "state": model.state_dict(),
                    "labels": channels,
                    "width": model.width,
                    "meta": {**info, "method": method},
                    "epoch": epoch + 1,
                    "loss": score,
                },
                folder / "progress.pt",
            )
        schedule.step()
        print(
            method,
            epoch + 1,
            round(score, 6),
            round(monotonic() - start, 1),
            flush=True,
        )
    (folder / "validation.json").write_text(json.dumps(entries, indent=2) + "\n")
    if method == "sparse":
        best_fit = torch.load(
            folder / "progress.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(best_fit["state"])
        with torch.no_grad():
            high = torch.cat(
                [
                    model(x[ix]).softmax(1)[:, 1:].max(1).values.cpu()
                    for ix in va.split(a.batch)
                ]
            )
        best_fit["threshold"] = float(torch.quantile(high, 0.75))
        torch.save(best_fit, folder / "progress.pt")
    (folder / "progress.pt").replace(last)


def fit(a):
    start = monotonic()
    torch.set_num_threads(1)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.2)
    a.output.mkdir(parents=True, exist_ok=True)
    channels, arrays, info = panel(a)
    meta = a.output / "input.json"
    if meta.exists() and json.loads(meta.read_text()) != info:
        raise ValueError("different training run")
    meta.write_text(json.dumps(info, sort_keys=True, indent=2) + "\n")
    x, split_id, exact, hit, bg = arrays
    for j in (1, 2):
        take = split_id == j
        print(
            j,
            "info",
            len(channels),
            take.sum(),
            "exact",
            exact[take].any(1).mean(),
            "any",
            hit[take].any(1).mean(),
            "multi",
            (hit[take].sum(1) > 1).mean(),
            "background",
            bg[take].sum(1).mean(),
            flush=True,
        )
    tensors = tuple(torch.as_tensor(x, device=device) for x in arrays)
    del arrays, x, split_id, exact, hit, bg
    for method in ("exact",) if a.complete else evidence.METHODS:
        fit_one(a, method, channels, tensors, info, start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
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
    p.add_argument("--complete", action="store_true")
    opts = p.parse_args()
    if min(opts.min_people, opts.stride, opts.batch, opts.epochs) < 1:
        p.error("need positive sample counts")
    fit(opts)
