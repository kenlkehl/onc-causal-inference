"""Fit conditional expert adjustments to independent single-arm residuals.

Forecasts on evaluation panels are not inputs to this program. Hold back one
in eight training designs as an independent factual comparison.
"""

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.study import ENDPOINTS
from oci.representation_lab import patient_update as update

from . import update_data
from .confirm_models import digest
from .extra_panel import checksum, put

WEIGHT = (1.0, 0.75, 1.0, 1.25)
SEEDS = (673587, 815452, 705466)
FITS = ("study", "individual")
INPUTS = ("stats", "dev", "base", "bounded")
BATCH = 24
EPOCHS = 48


def splits(ids):
    ids = np.asarray(ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) != len(set(ids))
        or (ids < 0).any()
        or (ids >= update_data.COUNT).any()
    ):
        raise ValueError("unknown patient experiment")
    # Assign whole experiments before checking support. The first six
    # folds train, the seventh selects an epoch and the last is untouched.
    groups = (np.random.default_rng(785521).permutation(update_data.COUNT) % 8)[ids]
    return (
        np.flatnonzero(groups < 6),
        np.flatnonzero(groups == 6),
        np.flatnonzero(groups == 7),
    )


def description(key, count):
    return {
        "data": key,
        "n": count,
        "seeds": list(SEEDS),
        "loss": list(WEIGHT),
        "source": digest(Path(__file__)),
        "model": digest(Path(update.__file__)),
        "batch": BATCH,
        "epochs": EPOCHS,
    }


def config(folder):
    result = json.loads((folder / "settings.json").read_text())
    if result != description(result["data"], result["n"]):
        raise ValueError("different historical fit or code")
    return result


def columns(batch):
    return {k: batch[k] for k in INPUTS}


def select(data, idx):
    return {name: v[idx] for name, v in data.items()}


def risk(out, q):
    return update.excess(out, q["base"], q["assigned"], q["residual"])


def weighted(losses):
    return (losses * losses.new_tensor(WEIGHT)).sum(-1)


def train(data, tr, va, kind, seed, *, epochs=EPOCHS):
    if np.intersect1d(tr, va).size or min(len(tr), len(va)) == 0:
        raise ValueError("disjoint training and validation studies required")
    device = data["dev"].device
    torch.manual_seed(seed)
    order = np.random.default_rng(seed)
    net = update.Update(kind).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    best = 0.0
    epoch = 0
    chosen = deepcopy(net.state_dict())
    losses = []
    with torch.no_grad():
        net.eval()
        z = select(data, va[:BATCH])
        torch.testing.assert_close(
            net(**columns(z)), z["base"], rtol=1.0e-6, atol=1.0e-6
        )
    validation = [
        torch.as_tensor(va[j : j + 2 * BATCH], device=device)
        for j in range(0, len(va), 2 * BATCH)
    ]
    for i in range(1, epochs + 1):
        net.train()
        history = []
        shuffle = torch.as_tensor(order.permutation(tr), device=device)
        for batch in shuffle.split(BATCH):
            f = select(data, batch)
            opt.zero_grad(set_to_none=True)
            value = risk(net(**columns(f)), f)
            weighted(value).mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.05)
            opt.step()
            history.append(value.detach())
        schedule.step()
        with torch.no_grad():
            net.eval()
            part = []
            for batch in validation:
                f = select(data, batch)
                part.append(risk(net(**columns(f)), f))
            scores = torch.stack([torch.cat(history).mean(0), torch.cat(part).mean(0)])
            scores = scores.detach().cpu()
            current = float(weighted(scores[1]))
            if not torch.isfinite(scores).all():
                raise FloatingPointError("nonfinite training")
            losses.append(scores.tolist())
            if current < best:
                epoch = i
                best = current
                chosen = deepcopy(net.state_dict())
            elif i - epoch >= 10:
                break
    net.load_state_dict(chosen)
    return net.eval(), epoch, losses


def store(folder, version, kind, seed, net, epoch, trace):
    meta = json.dumps(
        {
            "run": version,
            "kind": kind,
            "seed": seed,
            "epoch": epoch,
            "hidden": net.hidden,
        }
    )
    params = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    target = folder / f"{kind}_{seed}.npz"
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, config=meta, loss=np.asarray(trace), **params)
    tmp.replace(target)


def load_one(folder, version, kind, seed):
    with np.load(folder / f"{kind}_{seed}.npz", allow_pickle=False) as f:
        meta = json.loads(str(f["config"]))
        if meta["run"] != version or meta["kind"] != kind or meta["seed"] != seed:
            raise ValueError("wrong patient adjustment")
        net = update.Update(kind, hidden=meta["hidden"])
        state = {
            k: torch.from_numpy(f[k]) for k in f.files if k not in ("config", "loss")
        }
        if not all(v.isfinite().all() for v in state.values()):
            raise ValueError("nonfinite learned coefficients")
        net.load_state_dict(state)
        net.eval()
        log = f["loss"]
        j = meta["epoch"]
        score = weighted(torch.tensor(log[:, 1, :])).numpy()
        if (
            not np.isfinite(log).all()
            or not 0 <= j <= len(log)
            or (j > 0 and score[j - 1] > min(0.0, score.min()) + 1.0e-7)
            or (j == 0 and score.min() < -1.0e-7)
        ):
            raise ValueError("different validation choice")
        return net, j


def load(folder):
    version = checksum(config(folder))
    return {k: [load_one(folder, version, k, i)[0] for i in SEEDS] for k in FITS}


def report(data, ids, out):
    import pandas as pd

    result = load(out)
    dev = data["dev"].device
    rows = {}
    flags = []
    for models in result.values():
        for net in models:
            net.to(dev)
    with torch.no_grad():
        for j in range(0, len(ids), BATCH * 2):
            q = select(data, ids[j : j + 2 * BATCH])
            # The first three standardized descriptors encode endpoint class.
            # The reference means are strictly between zero and one.
            flags.append(classes(q["stats"], q["bounded"]))
            pred = {
                k: torch.stack([net(**columns(q)) for net in nets]).mean(0)
                for k, nets in result.items()
            }
            pred["half"] = (pred["individual"] + q["base"]) * 0.5
            for k, f in pred.items():
                rows.setdefault(k, []).append(risk(f, q).cpu().numpy())
    return pd.DataFrame(
        summarize(
            {k: np.concatenate(z) for k, z in rows.items()}, np.concatenate(flags)
        )
    )


def classes(stats, bounded):
    flags = stats[:, :3] > 0
    if not (flags.sum(1) == 1).all():
        raise ValueError("wrong endpoint indicators")
    indices = flags.int().argmax(1)
    if not torch.equal(indices != ENDPOINTS.index("continuous"), bounded):
        raise ValueError("wrong units in randomized studies")
    return indices.cpu().numpy()


def summarize(losses, groups):
    rows = []
    study = losses["study"]
    values = {**losses, "individual_vs_study": losses["individual"] - study}
    for name, m in values.items():
        for selection, idx in [("all", np.ones(len(m), bool))] + [
            (endpoint, groups == j) for j, endpoint in enumerate(ENDPOINTS)
        ]:
            x = m[idx]
            if len(x) < 2:
                continue
            single, diff, means, avg = x.T
            items = {
                "arm": single + 0.25 * diff,
                "individual": diff,
                "average": avg,
                "personalization": diff - avg,
                "mean_arm": means + 0.25 * avg,
                "objective": x @ np.array(WEIGHT),
            }
            row = {"method": name, "outcomes": selection, "cases": len(single)}
            for k, v in items.items():
                row[k] = float(np.mean(v))
                row[k + "_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
            rows.append(row)
    return rows


def run(a):
    start = time.perf_counter()
    trace = description(a.frozen, a.count)
    key = checksum(trace)
    if a.inspect and a.count != update_data.COUNT:
        raise ValueError("leave the last fold out of development")
    a.out.mkdir(parents=True, exist_ok=True)
    lock = a.out / "settings.json"
    if not lock.exists():
        put(lock, trace)
    if trace != config(a.out):
        raise ValueError("incompatible training run")
    idx, raw = update_data.load(a.data, a.frozen, a.count)
    tr, va, test = splits(idx)
    keep = test if a.inspect else np.sort(np.r_[tr, va])
    actual = update.tensor({k: x[keep] for k, x in raw.items()}, a.device)
    del raw
    print(key, len(idx), len(tr), len(va), len(test), flush=True)
    if a.inspect:
        x = report(actual, np.arange(len(keep)), a.out)
        x.to_csv(a.out / "factual.csv", index=False)
        print(x[x.outcomes == "all"].to_string(index=False))
        return
    tr, va = np.searchsorted(keep, tr), np.searchsorted(keep, va)
    for kind in FITS:
        for seed in SEEDS:
            path = a.out / f"{kind}_{seed}.npz"
            if not path.is_file():
                net, epoch, log = train(actual, tr, va, kind, seed)
                store(a.out, key, kind, seed, net, epoch, log)
            _, j = load_one(a.out, key, kind, seed)
            print(kind, seed, j, round(time.perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--frozen", required=True)
    p.add_argument("--count", type=int, default=update_data.COUNT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--inspect", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.14)
    run(args)
