"""Train on unlabeled, paired full and incomplete auxiliary records."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning import inference
from oci.representation_lab import coarsening as model
from oci.representation_lab import each_visit

from . import raw_histories, visit_archive
from .confirm_models import digest
from .extra_panel import checksum
from .reader_panel import atomic
from .series_fit import partitions
from .transport_features import SHA


def combine(parts):
    widths = {z.features.shape[1] for z in parts}
    if len(widths) != 1:
        raise ValueError("different note encoders")
    return each_visit.Visits(
        np.vstack([z.features for z in parts]),
        np.concatenate([z.dates for z in parts]),
        np.concatenate([z.lengths for z in parts]),
        np.r_[0, np.concatenate([np.diff(z.patients) for z in parts]).cumsum()],
    )


def source(a):
    if digest(a.bundle / "model.json") != SHA["large"]:
        raise ValueError("different language model")
    return model.Fixed(inference.load(a.bundle, device=a.device).reader).eval()


def setup(a):
    groups = raw_histories.split(a.root, "auxiliary")
    ids, _, _, train, valid = partitions(groups)
    for name, rows in raw_histories.split(a.root, "develop"):
        if np.intersect1d(rows, ids).size:
            raise ValueError("shared historical and study patient")
    pieces = []
    spec = {}
    for name, rows in groups:
        version = visit_archive.version(a, "auxiliary", name)
        file = a.cache / "auxiliary" / (name + ".npz")
        pieces.append(visit_archive.read(file, version, rows))
        spec[name] = digest(file)
    records = combine(pieces)
    if records.n != len(ids) or (np.diff(records.patients) < 1).any():
        raise ValueError("need complete original histories")
    identity = {
        "weights": SHA["large"],
        "code": {
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(model.__file__),
                Path(each_visit.__file__),
                Path(visit_archive.__file__),
            ]
        },
        "sites": spec,
        "train": checksum(ids[train].tolist()),
        "valid": checksum(ids[valid].tolist()),
        "settings": {"seed": a.seed, "batch": a.batch, "epochs": a.epochs, "lr": a.lr},
        "architectures": list(model.ARCH),
        "coverage": list(model.SCHEMES),
    }
    return records, train, valid, identity


def loss(pred, target):
    return (pred - target).square().mean()


def train(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.24)
    if min(a.epochs, a.batch) < 1 or not (0 < a.lr < 1):
        raise ValueError("invalid optimizer")
    started = time.monotonic()
    reader = source(a)
    data, tr, va, spec = setup(a)
    a.out.mkdir(parents=True, exist_ok=False)
    atomic(a.out / "study.json", spec)
    panel = model.Panel(data, a.device)
    complete = model.encode(panel, reader, {}, batch=a.batch)["identity"]
    if not np.isfinite(complete).all():
        raise ValueError("missing complete-chart targets")
    targets = torch.as_tensor(complete, device=a.device)
    torch.manual_seed(a.seed)
    nets = {k: model.Adapter(k).to(a.device) for k in model.ARCH}
    params = [w for net in nets.values() for w in net.parameters()]
    optim = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, a.epochs, eta_min=0.08 * a.lr
    )
    rng = np.random.default_rng([a.seed, 5])
    valid = model.draw(data.patients, data.dates, np.random.default_rng([a.seed, 32]))
    best = {k: np.inf for k in nets}
    record = []
    print(
        "history",
        len(tr),
        len(va),
        len(data.dates),
        round(time.monotonic() - started, 1),
        flush=True,
    )
    for epoch in range(a.epochs + 1):
        if epoch:
            order = rng.permutation(tr)
            selection = model.draw(data.patients, data.dates, rng)
            for net in nets.values():
                net.train()
            for start in range(0, len(order), a.batch):
                ix = order[start : start + a.batch]
                visible, x = panel.batch(ix, selection)
                if not len(visible):
                    continue
                proposal = reader(x)
                labels = targets.index_select(
                    0, torch.as_tensor(ix[visible], device=a.device)
                )
                optim.zero_grad(set_to_none=True)
                risk = sum(loss(net(x, proposal), labels) for net in nets.values())
                risk.backward()
                for net in nets.values():
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), 1.0, error_if_nonfinite=True
                    )
                optim.step()
            schedule.step()
        for net in nets.values():
            net.eval()
        preds = model.encode(
            panel, reader, nets, rows=va, selected=valid, batch=a.batch
        )
        available = np.isfinite(preds["identity"][:, 0])
        if not available.any():
            raise ValueError("no observed histories")
        err = {
            k: float(np.sqrt(np.mean((v[available] - complete[va[available]]) ** 2)))
            for k, v in preds.items()
        }
        if not np.isfinite(list(err.values())).all():
            raise ValueError("non-finite held prediction")
        print(
            epoch,
            int(available.sum()),
            {k: round(e, 6) for k, e in err.items()},
            round(time.monotonic() - started, 1),
            flush=True,
        )
        record.append({"epoch": epoch, "available": int(available.sum()), **err})
        for k, net in nets.items():
            if err[k] < best[k]:
                best[k] = err[k]
                path = a.out / (k + ".pt")
                tmp = path.with_suffix(".writing")
                torch.save(
                    {
                        "model": net.state_dict(),
                        "kind": k,
                        "epoch": epoch,
                        "identity": checksum(spec),
                    },
                    tmp,
                )
                tmp.replace(path)
        atomic(a.out / "training.json", {"history": record})
    atomic(
        a.out / "best.json",
        {"rmse": best, "weights": {k: digest(a.out / (k + ".pt")) for k in nets}},
    )


def restore(a):
    spec = json.loads((a.out / "study.json").read_text())
    log = json.loads((a.out / "best.json").read_text())
    if (
        spec["weights"] != SHA["large"]
        or spec["code"][Path(model.__file__).name] != digest(Path(model.__file__))
        or spec["code"][Path(__file__).name] != digest(Path(__file__))
    ):
        raise ValueError("different adapter version")
    models = {}
    for k in model.ARCH:
        path = a.out / (k + ".pt")
        if log["weights"][k] != digest(path):
            raise ValueError("wrong adapter")
        package = torch.load(path, weights_only=True, map_location="cpu")
        if package["identity"] != checksum(spec) or package["kind"] != k:
            raise ValueError("unrecognized training source")
        net = model.Adapter(k)
        net.load_state_dict(package["model"])
        models[k] = net.to(a.device).eval()
    return models, log


def paths(p):
    visit_archive.paths(p)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, default=256)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    paths(p)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=0.0018)
    p.add_argument("--seed", type=int, default=925041)
    train(p.parse_args())
