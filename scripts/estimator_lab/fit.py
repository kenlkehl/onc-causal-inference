"""Fit four sets of mixture weights from randomized factual outcome statistics."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from oci.estimator_lab import information
from oci.estimator_lab.network import channel_weights, predictors


def configuration(broad):
    if broad:
        from .broad_factual import fingerprint

        mode = "arm_mixer_v2"
    else:
        from .factual import fingerprint

        mode = "arm_mixer_v1"
    names, _ = predictors(mode)
    return mode, names, fingerprint()


def load(root, max_examples, broad=False, *, limited=False):
    blocks = []
    _, names, expected = configuration(broad)
    if limited:
        if not broad:
            raise ValueError("limited-support data require expanded predictors")
        from .support_factual import fingerprint

        expected = fingerprint()
    for path in sorted(root.glob("block_*.npz")):
        if int(path.stem.split("_")[1]) >= max_examples:
            continue
        with np.load(path, allow_pickle=False) as d:
            if str(d["digest"]) != expected or tuple(d["names"]) != names:
                raise ValueError("training code or prediction order mismatch")
            blocks.append({k: d[k] for k in ("index", "features", "gram", "rhs", "info")})
    if not blocks:
        raise ValueError("no episodes")
    data = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    if not np.array_equal(data["index"], np.arange(max_examples)):
        raise ValueError("need all requested examples, in order")
    return data


def score(w, g, c):
    w = w.reshape(-1, 2, 2 * w.shape[-1])
    # Midpoint and contrast errors, separately for individual and average.
    # Unknown label-only constants cancel in comparisons and optimization.
    return torch.einsum("bdj,bdkj->bdk", w, torch.einsum("bdklj,bdl->bdkj", g, w) - 2.0 * c)


def gate(z, net, multiplier=None):
    w = net(z).view(len(z), 4, -1).softmax(-1)
    if multiplier is None:
        return w
    changed = w[:, 3] * multiplier
    removed = (w[:, 3] - changed).sum(-1)
    # Redistribute to the common response model at index 2.
    returned = torch.nn.functional.pad(removed[:, None], (2, w.shape[2] - 3))
    return torch.cat((w[:, :3], (changed + returned)[:, None]), dim=1)


def subset(values, rows):
    return None if values is None else values[rows]


def fit(features, g, c, train, valid, weights, seed, hidden, epochs, multiplier=None):
    torch.manual_seed(seed)
    pieces = []
    p = features.shape[1]
    for k in hidden:
        pieces.extend([nn.Linear(p, k), nn.Tanh(), nn.Dropout(0.15)])
        p = k
    pieces.append(nn.Linear(p, 2 * g.shape[-1]))
    model = nn.Sequential(*pieces)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.04)
    best = float("inf")
    winner = None
    history = []
    for epoch in range(epochs):
        order = train[torch.randperm(len(train))]
        model.train()
        for batch in order.split(96):
            w = gate(features[batch], model, subset(multiplier, batch))
            val = score(w, g[batch], c[batch])
            loss = (val * weights).sum((1, 2)).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            w = gate(features[valid], model, subset(multiplier, valid))
            vals = score(w, g[valid], c[valid])
            avg = float((vals.mean(0) * weights).sum())
        history.append(avg)
        if avg < best:
            best = avg
            best_epoch = epoch
            winner = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= 20:
            break
    model.load_state_dict(winner)
    return model, best_epoch, history


def train(
    root,
    out,
    n,
    seeds=3,
    epochs=125,
    loss=(1.0, 0.45, 1.0, 0.8),
    architectures=((), (24,), (40, 20)),
    broad=False,
    limited_root=None,
    limited_count=0,
    supported_only=False,
    shrinkage="free",
    projection=None,
):
    torch.set_num_threads(1)
    mode, names, digest = configuration(broad)
    data = load(root, n, broad)
    if bool(limited_root) != (limited_count > 0) or limited_count < 0:
        raise ValueError("provide both the supplementary directory and its episode count")
    flags = np.random.default_rng(7102).random(n) < 0.18
    extra_digest = ""
    if limited_count:
        from .support_factual import fingerprint

        extra_digest = fingerprint()
        more = load(limited_root, limited_count, broad, limited=True)
        data = {k: np.concatenate([data[k], more[k]]) for k in data}
        flags = np.r_[flags, np.random.default_rng(536834).random(limited_count) < 0.18]
    unsupported = int(np.sum(data["info"][:, -1] == 0))
    if supported_only:
        keep = data["info"][:, -1] > 0
        data = {k: v[keep] for k, v in data.items()}
        flags = flags[keep]
    if not flags.any() or flags.all():
        raise ValueError("need more examples for validation and fitting")
    if len(loss) != 4 or min(loss) < 0 or not np.isfinite(loss).all() or sum(loss) == 0:
        raise ValueError("expected four finite nonnegative loss weights with a positive total")
    train = torch.from_numpy(np.flatnonzero(~flags))
    valid = torch.from_numpy(np.flatnonzero(flags))
    raw = data["features"]
    x, scale = information.transform(raw, shrinkage)
    multiplier = None if scale is None else torch.as_tensor(scale, dtype=torch.float32)
    center = x[~flags].mean(0)
    sd = np.maximum(x[~flags].std(0), 1.0e-4)
    z = torch.tensor(np.clip((x - center) / sd, -4.0, 4.0), dtype=torch.float32)
    gram, rhs = data["gram"], data["rhs"]
    extra_loss = {}
    if projection is not None:
        from dataclasses import asdict

        from oci.representation_lab.calibration import moments

        gram, rhs = moments(gram, rhs, projection)
        extra_loss["projection_loss"] = asdict(projection)
    g = torch.tensor(gram, dtype=torch.float32)
    c = torch.tensor(rhs, dtype=torch.float32)
    weights = torch.tensor(loss, dtype=g.dtype).reshape(2, 2)
    info = data["info"]
    params = {
        "names": np.asarray(names),
        "format": mode,
        "digest": digest,
        "center": center,
        "sd": sd,
        "episodes": len(flags),
        "limited_digest": extra_digest,
        "limited_count": limited_count,
        "shrinkage": np.asarray(shrinkage),
    }
    if extra_loss:
        params["projection_loss"] = json.dumps(extra_loss["projection_loss"], sort_keys=True)
    records = []
    with torch.no_grad():
        wf = torch.eye(len(names))[:, None, None, :].expand(-1, len(valid), 4, -1)
        ref = score(wf[3], g[valid], c[valid])
        report = {
            "samples": len(flags),
            "initial": n,
            "limited": limited_count,
            "limited_digest": extra_digest,
            "supported_only": supported_only,
            "shrinkage": shrinkage,
            "version": mode,
            "digest": digest,
            "train": len(train),
            "validation": len(valid),
            "unsupported": unsupported,
            "assigned_fraction": float(info[:, -3].mean()),
            "objective": loss,
            **extra_loss,
            "input_sha256": hashlib.sha256(
                b"".join(arr.tobytes() for arr in data.values())
            ).hexdigest(),
        }

        def show(name, s):
            change = (s - ref).numpy()
            weighted = (change * np.array(loss).reshape(2, 2)).sum((1, 2))
            val = {
                "method": name,
                "loss": float(weighted.mean()),
                "se": float(weighted.std() / np.sqrt(len(weighted))),
                "mean": change.mean(0).tolist(),
            }
            print(name, np.round([val["loss"], val["se"]], 5), np.round(change.mean(0).ravel(), 4))
            return val

        report["experts"] = [
            show(name, score(wf[k], g[valid], c[valid])) for k, name in enumerate(names)
        ]
    all_weights = []
    for shape in architectures:
        for seed in range(seeds):
            j = len(records)
            model, ep, hist = fit(
                z, g, c, train, valid, weights, 6080247 + 100 * j, shape, epochs, multiplier
            )
            with torch.no_grad():
                w = gate(z[valid], model, subset(multiplier, valid))
                records.append({"hidden": shape, "epoch": ep, "validation_loss": hist})
                all_weights.append(w)
                layers = [layer for layer in model if isinstance(layer, nn.Linear)]
                params[f"layers{j}"] = len(layers)
                for i, layer in enumerate(layers):
                    params[f"W{j}_{i}"] = layer.weight.T.numpy()
                    params[f"b{j}_{i}"] = layer.bias.numpy()
    params["count"] = len(records)
    all_weights = torch.stack(all_weights)
    report["families"] = []
    for shape, indices in zip(architectures, all_weights.split(seeds), strict=True):
        report["families"].append(show(str(shape), score(indices.mean(0), g[valid], c[valid])))
    w = all_weights.mean(0)
    report["total"] = show("mixture", score(w, g[valid], c[valid]))
    report["fits"] = records
    report["channel_weights"] = w.mean(0).tolist()
    for k in range(min(100, len(valid))):
        np.testing.assert_allclose(
            channel_weights(raw[valid[k]], params), w[k].numpy(), atol=2.0e-6, rtol=1.0e-5
        )
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        raise FileExistsError(out)
    np.savez_compressed(out, **params)
    report["weight_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=125)
    p.add_argument("--loss", type=float, nargs=4, default=[1.0, 0.45, 1.0, 0.8])
    p.add_argument("--broad", action="store_true")
    p.add_argument("--limited-root", type=Path)
    p.add_argument("--limited-count", type=int, default=0)
    p.add_argument("--supported-only", action="store_true")
    p.add_argument("--shrinkage", choices=information.RULES, default="free")
    p.add_argument("--projection", choices=("directions", "variation"))
    a = p.parse_args()
    penalty = None
    if a.projection:
        from oci.representation_lab.calibration import Penalty

        penalty = Penalty(mode=a.projection)
    train(
        a.root,
        a.out,
        a.count,
        a.seeds,
        a.epochs,
        a.loss,
        broad=a.broad,
        limited_root=a.limited_root,
        limited_count=a.limited_count,
        supported_only=a.supported_only,
        shrinkage=a.shrinkage,
        projection=penalty,
    )
