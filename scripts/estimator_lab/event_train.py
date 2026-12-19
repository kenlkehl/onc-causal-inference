"""Train a neural time model over frozen note states using factual studies."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.directions import fit
from oci.note_learning.events import EventConfig, EventStore, EventTasks, Observations
from oci.note_learning.relative import packs, paired_arms, within_risk
from oci.note_learning.response import labels

from .confirm_models import digest
from .event_cache import load
from .raw_histories import split
from .sequence_trials import digest as rows_sha


def trials(path, all_ids, subset):
    ix = np.searchsorted(all_ids, subset)
    np.testing.assert_array_equal(all_ids[ix], subset)
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"identity", "treatment", "response"} or str(f["identity"]) != rows_sha(
            all_ids
        ):
            raise ValueError("unaligned auxiliary data")
        return f["treatment"][ix], f["response"][ix]


def groups(a):
    spec = json.loads(a.net.with_suffix(".json").read_text())
    source = digest(a.net)
    if digest(a.outcomes) != spec["trials"]:
        raise ValueError("the supervision must match the original encoder")
    samples = split(a.root, "auxiliary")
    all_ids = np.sort(np.concatenate([rows for _, rows in samples]))
    which = spec["controls"].get("indices") or list(range(len(samples)))
    rng = np.random.default_rng(19351)
    ids, sites, obs, tr, va, ref = [], [], [], [], [], []
    offset = 0
    for j in which:
        name, rows = samples[j]
        data = load(a.records, "auxiliary", name, rows, source)
        obs.append(data)
        size = len(rows)
        perm = rng.permutation(size) + offset
        u, v = round(0.05 * size), round(0.15 * size)
        ref.append(perm[:u])
        va.append(perm[u:v])
        tr.append(perm[v:])
        ids.append(rows)
        sites.append(np.full(len(rows), j))
        offset += size
    r, t, v, people, g = map(np.concatenate, (ref, tr, va, ids, sites))
    for key, index in zip(("train", "valid", "ref"), (t, v, r), strict=True):
        if spec[key + "_sha"] != rows_sha(people[index]):
            raise ValueError("partition changed")
    if len(np.unique(people)) != len(people):
        raise ValueError("reused records in auxiliary populations")
    return spec, source, Observations.concatenate(obs), all_ids, people, g, r, t, v


@torch.no_grad()
def evaluate(model, store, held, target, site, batch):
    model.eval()
    pred = torch.cat([model(store, held[j : j + batch]) for j in range(0, len(held), batch)])
    ix = torch.as_tensor(held, device=store.device)
    return within_risk(pred, target.index_select(0, ix), site[held]).cpu().numpy()


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    if min(a.patience, a.epochs) < 1 or a.batch < 3 or not 0.0 < a.lr < 0.1:
        raise ValueError("invalid optimization")
    cuda = torch.device(a.device).type == "cuda"
    if cuda:
        torch.cuda.set_per_process_memory_fraction(0.16)
        torch.set_float32_matmul_precision("high")
    start = time.monotonic()
    spec, source, obs, all_ids, people, site, r, t, v = groups(a)
    if (obs.ptr[1:] == obs.ptr[:-1]).any():
        raise ValueError("empty training patient")
    train, y = trials(a.outcomes, all_ids, people)
    target = torch.as_tensor(labels(train, y, r), device=a.device)
    assigned = torch.as_tensor(train, device=a.device)
    store = EventStore(obs, a.device)
    config = EventConfig(obs.X.shape[1], a.width, a.units, a.clocks, a.dropout, not a.no_dates)
    model = EventTasks(config, y.shape[1]).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02, fused=cuda)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=0.08 * a.lr)
    best = np.inf
    chosen = 0
    a.out.mkdir(parents=True, exist_ok=False)
    print("patients", len(t), len(v), "observations", len(obs.days), "features", config, flush=True)
    for epoch in range(a.epochs + 1):
        objective = []
        if epoch:
            model.train()
            for ix in packs(t, site, a.batch, seed=a.seed + epoch):
                k = torch.as_tensor(ix, device=a.device)
                opt.zero_grad(set_to_none=True)
                p = model(store, ix)
                loss = paired_arms(p, target.index_select(0, k), assigned.index_select(0, k))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                objective.append(loss.detach())
            sched.step()
        metric = evaluate(model, store, v, target, site, a.batch)
        train_loss = torch.stack(objective).mean().item() if objective else 0.0
        value = float(metric[0] + 0.25 * metric[1])
        if not np.isfinite(train_loss + value):
            raise FloatingPointError("nonfinite risk")
        print(
            epoch,
            "train",
            round(train_loss, 6),
            "validation",
            np.round(metric, 6),
            round(value, 6),
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        if value < best:
            best = value
            chosen = epoch
            controls = {k: w for k, w in vars(a).items() if not isinstance(w, Path)}
            info = {
                "source": source,
                "partitions": spec,
                "config": asdict(config),
                "epoch": epoch,
                "validation": metric.tolist(),
                "controls": controls,
            }
            weights = {k: b.detach().cpu() for k, b in model.reader.state_dict().items()}
            torch.save({"info": info, "weights": weights}, a.out / "best.pt")
            (a.out / "best.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        elif epoch - chosen >= a.patience:
            break
    weights = torch.load(a.out / "best.pt", weights_only=True, map_location=a.device)
    model.reader.load_state_dict(weights["weights"])
    model.eval()
    features = model.reader.predict(store)
    if digest(a.other) == spec["trials"]:
        raise ValueError("need separate orientation tasks")
    treatment, outcome = trials(a.other, all_ids, people)
    reference = np.zeros(len(people), dtype=bool)
    reference[r] = True
    basis = fit(features, treatment, outcome, site, reference, rank=a.rank)
    basis.save(a.out / "basis.npz", digest(a.out / "best.pt"))
    track = {"tasks": digest(a.other), "basis": digest(a.out / "basis.npz"), "rank": a.rank}
    (a.out / "basis.json").write_text(json.dumps(track, indent=2) + "\n")
    print("selected", chosen, best, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("net", type=Path)
    p.add_argument("records", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--outcomes", type=Path, default=Path("lab/chart_tasks/facts.npz"))
    p.add_argument("--other", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--no-dates", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--lr", type=float, default=0.0015)
    for key, val in {
        "patience": 8,
        "epochs": 50,
        "batch": 128,
        "seed": 881233,
        "width": 128,
        "units": 96,
        "clocks": 12,
        "rank": 48,
    }.items():
        p.add_argument("--" + key, type=int, default=val)
    run(p.parse_args())
