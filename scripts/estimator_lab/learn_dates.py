"""Learn the PFN's numeric pathway from chart completion alone.

Each pretraining example consists of a randomly thinned historical chart,
plus response labels derived exclusively from notes on *other* dates of the
same chart. The exported representation uses all supplied pretreatment notes.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import amount_identity, mapped, readers
from oci.representation_lab import hidden_dates as dates

from . import amount_fit, amount_read
from .confirm_models import digest
from .pfn_learn import read
from .pfn_numkm import align, exact_panel
from .raw_histories import split
from .reader_features import save
from .sequence_trials import digest as people
from .series_fit import partitions


def identity():
    return {
        p.name: digest(p)
        for p in [
            Path(__file__),
            Path(dates.__file__),
            Path(readers.__file__),
            Path(mapped.__file__),
            Path(mapped.__file__).with_name("streams.py"),
            Path(amount_identity.__file__),
        ]
    }


def patient_indices(groups, rows):
    ids, _, _, tr, va = partitions(groups)
    if not np.isin(rows, ids).all() or len(rows) != len(np.unique(rows)):
        raise ValueError("expected unique historical patients")
    return np.flatnonzero(np.isin(rows, ids[tr])), np.flatnonzero(
        np.isin(rows, ids[va])
    )


def subset(ids, stride, block=64):
    return ids[(np.arange(len(ids)) // block) % stride == 0]


def historical(a, info):
    # Trace the earlier type dictionary's training and validation patients.
    # Use only anonymous identifiers for this check.
    groups = split(a.root, "auxiliary")
    if info["code"] != digest(Path(amount_fit.__file__)) or info["slots"] != 128:
        raise ValueError("different numeric dictionary")
    used = []
    sample = []
    sources = {}
    for j, (key, expected) in enumerate(groups):
        raw = a.raw / "auxiliary" / key
        with np.load(raw / "records.npz", allow_pickle=False) as f:
            ids = f["patients"]
            if str(f["split"]) != "auxiliary":
                raise ValueError("different historical population")
        np.testing.assert_array_equal(np.sort(ids), expected)
        sample.append(subset(ids, info["stride"]))
        if j >= a.sites:
            continue
        cache = a.cache / "auxiliary" / key
        with np.load(cache / "000000.npz", allow_pickle=False) as f:
            meta = json.loads(str(f["identity"]))
        if (
            meta != info["sources"][key]
            or meta["notes"] != digest(raw / "records.npz")
            or meta["tokens"] != digest(raw / "tokens.bin")
        ):
            raise ValueError("different note input")
        used.extend(mapped.panels(cache, ids, "auxiliary", stride=a.stride))
        sources[key] = meta
    prior = np.concatenate(sample)
    for key, ix in zip(["train", "valid"], patient_indices(groups, prior), strict=True):
        if people(prior[ix]) != info[key]:
            raise ValueError("inconsistent masking population")
    h = mapped.stack(used)
    tr, va = patient_indices(groups, h.rows)
    d = dates.Dates.identify(h)
    # Caps can allow the volume of a hidden visit to affect retention on
    # the visible dates. Exclude truncated charts during this pretraining.
    enough = (np.diff(d.person) >= 2) & (h.counts[:, 0] == h.counts[:, 1])
    tr = tr[enough[tr]]
    va = va[enough[va]]
    if min(len(tr), len(va)) < 2:
        raise ValueError("too few repeated patients")
    spec = {
        "train": people(h.rows[tr]),
        "valid": people(h.rows[va]),
        "order": people(h.rows),
        "source": sources,
        "mentions": digest(a.dictionary / "model.pt"),
        "code": identity(),
        "stride": a.stride,
        "sites": a.sites,
        "train_n": len(tr),
        "valid_n": len(va),
        "patients": len(h.rows),
        "days": len(d.clock),
        "single": int(np.sum(np.diff(d.person) < 2)),
        "capped": int(np.sum(h.counts[:, 0] != h.counts[:, 1])),
    }
    return h, d, tr, va, spec


@torch.no_grad()
def channels(h, net, centers, device):
    indices = np.empty(len(h.values), np.int32)
    for i in range(0, len(indices), 16384):
        x = torch.as_tensor(h.anchors[i : i + 16384], device=device)
        z = amount_identity.coordinates(x, net(x))["joint"]
        cat, _ = amount_identity.assignment(z, centers["joint"])
        indices[i : i + len(cat)] = cat.cpu().numpy()
    return indices


def read_targets(file, spec):
    with np.load(file, allow_pickle=False) as f:
        if (
            set(f.files) != {"meta", "targets", "keys", "quantiles"}
            or json.loads(str(f["meta"])) != spec
        ):
            raise ValueError("incompatible auxiliary notes")
        y = f["targets"]
        scale = dates.Scale(f["keys"], f["quantiles"])
    if (
        y.shape != (spec["days"], dates.SLOTS)
        or np.isinf(y).any()
        or scale.keys.shape != (dates.SLOTS,)
        or scale.quantiles.shape != (dates.SLOTS, 256)
        or not np.isfinite(scale.quantiles).all()
        or (np.diff(scale.quantiles, axis=1) < 0).any()
        or len(np.unique(scale.keys)) != dates.SLOTS
    ):
        raise ValueError("invalid quantitative tasks")
    return y, scale


def prepare(a):
    net, centers, info = amount_read.load(a.dictionary, a.device)
    h, d, tr, va, spec = historical(a, info)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "dates.npz"
    if not path.exists():
        indices = channels(h, net, centers, a.device)
        scale = dates.Scale.learn(h, d, indices, tr)
        targets = scale.targets(h, d, indices)
        tmp = path.with_suffix(".tmp")
        with tmp.open("xb") as f:
            np.savez(
                f,
                targets=targets,
                keys=scale.keys,
                quantiles=scale.quantiles,
                meta=json.dumps(spec, sort_keys=True),
            )
        read_targets(tmp, spec)
        tmp.replace(path)
    y, scale = read_targets(path, spec)
    print(
        digest(path),
        len(h.rows),
        len(tr),
        len(va),
        len(y),
        np.isfinite(y).sum(),
        spec["capped"],
        flush=True,
    )


def part_indices(ids, n, seed=None):
    order = ids if seed is None else np.random.default_rng(seed).permutation(ids)
    if n < 2 or len(ids) < 2:
        raise ValueError("each batch needs another history for a control")
    for j in range(0, len(order), n):
        if j + n + 1 >= len(order):
            yield order[j:]
            return
        yield order[j : j + n]


def step(a, net, h, d, labels, ix, rng, *, check=False):
    shown, taken = d.split(ix, rng)
    batch = d.pack(h, shown, a.device)
    day, row = taken
    where = torch.as_tensor(row, device=a.device)
    clock = torch.as_tensor(dates.time_coordinate(d.clock[day]), device=a.device)
    target = torch.as_tensor(labels[day], device=a.device)
    with torch.autocast(
        device_type=torch.device(a.device).type,
        dtype=torch.bfloat16,
        enabled=not check and a.bf16,
    ):
        out = net(batch)

    def score(m):
        return dates.holdout(m, where, clock, target)

    if not check:
        return score(out)
    # A review-only negative control with other patients' forecasts.
    # Also fit a small local trend using exactly the visible measurements.
    visible, owner = shown
    sub = dates.Dates(np.r_[0, np.bincount(owner).cumsum()], None, d.clock[visible])
    linear = dates.separate(sub, labels[visible], np.arange(len(ix)))
    pred = out.clone()
    pred[:, :2] = torch.as_tensor(linear, device=a.device, dtype=out.dtype)
    null = torch.zeros_like(out)
    return torch.stack([score(out), score(pred), score(out.roll(1, 0)), score(null)])


@torch.no_grad()
def assess(a, model, h, d, labels, va):
    model.eval()
    rng = np.random.default_rng(360162)
    totals = (
        torch.stack(
            [
                step(a, model, h, d, labels, ix, rng, check=True)
                for ix in part_indices(va, a.batch)
            ]
        )
        .double()
        .sum(0)
    )
    if not totals.isfinite().all() or totals[0, 1] < 1:
        raise ValueError("missing validation targets")
    errors = (totals[:, 0] / totals[:, 1]).tolist()
    return dict(
        zip(("reader", "separate", "shuffle", "zero"), errors, strict=True),
        people=int(totals[0, 1]),
        occurrence=float(totals[0, 2] / totals[0, 3]),
        score=float(dates.loss(totals[0])),
    )


def schedule(a, targets):
    return {
        "step": a.rate,
        "seed": a.seed,
        "epochs": a.epochs,
        "batch": a.batch,
        "patience": a.patience,
        "bf16": a.bf16,
        "dates": digest(targets),
    }


def train(a):
    start = time.monotonic()
    torch.manual_seed(a.seed)
    _, _, info = amount_read.load(a.dictionary, "cpu")
    h, d, tr, va, spec = historical(a, info)
    source = a.out / "dates.npz"
    y, _ = read_targets(source, spec)
    setup = schedule(a, source)
    dest = a.out / a.kind
    dest.mkdir(parents=True, exist_ok=False)
    print("training", len(h.rows), len(tr), len(va), flush=True)
    model = dates.DateReader(a.kind).to(a.device)
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=a.rate,
        weight_decay=0.04,
        betas=(0.9, 0.98),
        fused=torch.device(a.device).type == "cuda",
    )
    s = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, a.epochs, eta_min=0.1 * a.rate
    )
    best = float("inf")
    chosen = -1
    for i in range(a.epochs + 1):
        total = []
        if i:
            model.train()
            rng = np.random.default_rng(a.seed + i + 2600553)
            for k, ix in enumerate(part_indices(tr, a.batch, a.seed + i)):
                optim.zero_grad(set_to_none=True)
                result = step(a, model, h, d, y, ix, rng)
                dates.loss(result).backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 0.4, error_if_nonfinite=True
                )
                optim.step()
                total.append(result.detach())
                if not (k + 1) % 100:
                    print(
                        i,
                        k + 1,
                        round(float(dates.loss(torch.stack(total).sum(0))), 5),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            s.step()
        scores = assess(a, model, h, d, y, va)
        elapsed = round(time.monotonic() - start, 1)
        value = scores["score"]
        if not np.isfinite(value):
            raise ValueError("nonfinite training")
        row = {
            "epoch": i,
            "elapsed": elapsed,
            "train": float(dates.loss(torch.stack(total).sum(0))) if i else None,
            **scores,
        }
        line = json.dumps(row, allow_nan=False)
        with (dest / "held.jsonl").open("a") as log:
            print(line, file=log)
        print(line, flush=True)
        if value < best:
            best = value
            chosen = i
            tmp = dest / "tmp"
            torch.save(
                {
                    "epoch": i,
                    "model": model.state_dict(),
                    "spec": spec,
                    "kind": a.kind,
                    "config": setup,
                    "eval": scores,
                },
                tmp,
            )
            tmp.replace(dest / "best.pt")
        elif i - chosen >= a.patience:
            break
    print("chosen", chosen, best, flush=True)


def saved(a):
    path = a.out / "dates.npz"
    checkpoint = {}
    inputs = {}
    for kind in ("pfn", "masked"):
        file = a.out / kind / "best.pt"
        state = torch.load(file, map_location="cpu", weights_only=True)
        if (
            state["kind"] != kind
            or state["spec"]["code"] != identity()
            or state["spec"]["mentions"] != digest(a.dictionary / "model.pt")
            or state["config"]["dates"] != digest(path)
        ):
            raise ValueError("mismatched hidden-day training")
        if inputs and inputs != {"spec": state["spec"], "config": state["config"]}:
            raise ValueError("unmatched training schedules")
        inputs = {"spec": state["spec"], "config": state["config"]}
        model = dates.DateReader(kind)
        model.load_state_dict(state["model"])
        checkpoint[kind] = (model.to(a.device).eval(), digest(file))
    _, scale = read_targets(path, inputs["spec"])
    return checkpoint, scale, inputs


@torch.no_grad()
def export(a):
    start = time.monotonic()
    models, scale, inputs = saved(a)
    if inputs["spec"]["sites"] != 21:
        raise ValueError("need the full set of historical cohorts")
    density, centers, _ = amount_read.load(a.dictionary, a.device)
    excluded = np.concatenate([r for _, r in split(a.root, "auxiliary")])
    train = next(iter(inputs["spec"]["source"].values()))
    for key, rows in split(a.root, "develop"):
        if np.intersect1d(rows, excluded).size:
            raise ValueError("development patient trained")
        h, src = exact_panel(a, key, rows)
        if any(
            src[k] != train[k] for k in ("code", "codec", "vocab", "encoder", "block")
        ):
            raise ValueError("different embedding model")
        raw = {}
        spec = {"source": src, "code": digest(Path(__file__))}
        d = dates.Dates.identify(h)
        labels = scale.targets(h, d, channels(h, density, centers, a.device))
        index = align(h.rows, rows)
        raw["view_day_separate"] = dates.separate(d, labels, index).reshape(
            len(rows), -1
        )
        for kind, (model, sha) in models.items():
            x = read(model.reader, h, index, a.batch, a.device)
            outputs = model.predictions(x)
            tag = "view_day_" + kind
            raw[tag] = outputs[:, :2].flatten(1).cpu().numpy()
            raw[tag + "_hidden"] = x.cpu().numpy()
            raw[tag + "_recording"] = outputs[:, 2].cpu().numpy()
            spec[kind] = sha
        if any((not np.isfinite(v).all()) for v in raw.values()):
            raise ValueError("nonfinite readings")
        save(a.out / "values" / "develop" / (key + ".npz"), spec, rows, "develop", raw)
        print(key, len(rows), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=("prepare", "train", "export"))
    p.add_argument("--kind", choices=("pfn", "masked"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--dictionary", type=Path, default=Path("lab/reader_work/discovered")
    )
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--sites", type=int, choices=range(1, 22), default=21)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=913071)
    p.add_argument("--rate", type=float, default=0.001)
    p.add_argument("--bf16", action="store_true")
    p.set_defaults(group="develop", block=64)
    a = p.parse_args()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.27)
    elif a.bf16:
        p.error("training in BF16 requires CUDA")
    if a.mode == "train" and a.kind is None:
        p.error("choose the numeric input")
    if min(a.batch, a.stride, a.epochs, a.patience) < 1 or not 0 < a.rate < 0.1:
        p.error("invalid training schedule")
    {"train": train, "prepare": prepare, "export": export}[a.mode](a)
