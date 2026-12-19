"""Optimizer and parameterization sensitivity for the binary two-stage MLP.

Development truth is used only to choose a fixed rate per architecture. No
oracle label enters fitting, checkpoint selection or query calibration.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold, StratifiedKFold
from torch import nn

from oci.evaluation.reference_features import reference_matrices
from scripts.evaluate_pfn_v5_pilot import controls

from . import mlp
from .analyze import read, write
from .classical import impute, measures, reconstruct
from .evaluate import fingerprint
from .panels import structural

DEV = range(28666510, 28666518)
REPLICATION = range(28666710, 28666742)
ARCH = ("dense", "scaled")
RATES = (0.03, 0.10, 0.25)
LAWS = ("main", "pair", "null", "confounder")


class Scaled(nn.Module):
    def __init__(self, p, d, seed):
        super().__init__()
        self.hidden = mlp.model(p, d, seed)
        self.scale = nn.Parameter(torch.full((p,), 0.02))
        self.linear = nn.Linear(p, d, bias=False)
        nn.init.zeros_(self.linear.weight)

    def forward(self, x):
        z = x * self.scale
        return self.hidden(z) + self.linear(z)


def fitted(
    x,
    values,
    train,
    valid,
    query,
    stage,
    arch,
    rate,
    seed,
    epochs,
    endpoint="binary",
    known_zero=False,
):
    a, b = reference_matrices(x[train], np.concatenate([x[valid], query]), 10.0)
    xfit = mlp.tensor(a)
    hold, apply = mlp.tensor(b).split([len(valid), len(query)])
    z = mlp.tensor(values)
    labels = z[train]
    target = z[valid]
    if stage == "first":
        d = 2
        binary = endpoint == "binary"
        offset = labels.mean(0)
        offset[0] = torch.logit(offset[0], eps=1e-5)
        if binary:
            offset[1] = torch.logit(offset[1], eps=1e-5)
        scale = max(float(labels[:, 1].std(unbiased=False)), 1e-6)

        def loss(g, v):
            if binary:
                return F.binary_cross_entropy_with_logits(g + offset, v)
            return F.binary_cross_entropy_with_logits(
                g[:, 0] + offset[0], v[:, 0]
            ) + 0.5 * F.mse_loss(g[:, 1], (v[:, 1] - offset[1]) / scale)

        def predict(g):
            # Match mlp.fit_nuisance_fold's per-head layout. Tiny sigmoid
            # rounding differences can change stopping in the second network.
            tscore, yscore = (g + offset).T
            response = yscore.sigmoid() if binary else offset[1] + scale * g[:, 1]
            return torch.stack([tscore.sigmoid(), response], dim=1)

        def errors(g):
            return ((predict(g) - target) ** 2).mean(0)
    else:
        d = 1
        r, s = values[train].T.copy()
        intercept = 0.0 if known_zero else float((r @ s) / (r @ r))
        scale = max(float(np.sqrt(np.mean(s**2) / np.mean(r**2))), 1e-6)

        def loss(g, v):
            return F.mse_loss(
                v[:, 0] * g[:, 0], (v[:, 1] - v[:, 0] * intercept) / scale
            )

        def predict(g):
            return g * scale + intercept

        def errors(g):
            return (
                (target[:, 1] - target[:, 0] * predict(g)[:, 0])
                .square()
                .mean()
                .reshape(1)
            )

    net = (Scaled if arch == "scaled" else mlp.model)(a.shape[1], d, seed)
    if arch == "adam":
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.003, weight_decay=0.01, fused=True
        )
    else:
        opt = torch.optim.SGD(
            net.parameters(), lr=rate, momentum=0.9, weight_decay=0.0001
        )
    best = np.full(d, np.inf)
    steps = np.zeros(d, dtype=int)
    snapshots = [None] * d
    for epoch in range(epochs[-1] + 1):
        if epoch:
            net.train()
            for batch in torch.randperm(len(xfit)).split(256):
                opt.zero_grad(set_to_none=True)
                loss(net(xfit[batch]), labels[batch]).backward()
                if arch != "adam":
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        if epoch in epochs:
            net.eval()
            with torch.no_grad():
                g = net(hold)
                if known_zero:
                    g = g - net(xfit).mean(0)
                scores = errors(g).numpy()
            if not np.isfinite(scores).all():
                raise ValueError("nonfinite validation errors")
            for k in range(d):
                if scores[k] < best[k]:
                    best[k] = scores[k]
                    steps[k] = epoch
                    snapshots[k] = copy.deepcopy(net.state_dict())
    prediction = []
    with torch.no_grad():
        for k, state in enumerate(snapshots):
            net.load_state_dict(state)
            g = net(apply)
            if stage == "first":
                prediction.append(predict(g)[:, k].double().numpy())
            else:
                prediction.append(g[:, k].double().numpy() * scale + intercept)
    return np.column_stack(prediction), steps


def estimate(
    x,
    t,
    y,
    query,
    arch,
    rate,
    epochs=mlp.EPOCHS,
    *,
    endpoint="binary",
    event=None,
    constant=False,
):
    t = t.astype(float)
    y = y.astype(float)
    folds = StratifiedKFold(
        n_splits=min(3, int(t.sum()), int(len(t) - t.sum())),
        shuffle=True,
        random_state=41,
    )
    values = np.column_stack([t, y])
    ctx = np.empty_like(values)
    arms = []
    early = []
    for k, (other, held) in enumerate(folds.split(x, t)):
        seed = 624506 + k
        valid, train = np.split(
            np.random.default_rng(seed).permutation(other), [len(other) // 5]
        )
        work = impute(y, event, t, train)
        values[held, 1] = work[held]
        pred, step = fitted(
            x,
            np.column_stack([t, work]),
            train,
            valid,
            np.concatenate([x[held], query]),
            "first",
            arch,
            rate,
            seed,
            epochs,
            endpoint=endpoint,
        )
        ctx[held] = pred[: len(held)]
        arms.append(pred[len(held) :])
        early.append(step)
    ctx[:, 0] = np.clip(ctx[:, 0], 0.05, 0.95)
    mean = np.mean(arms, axis=0)
    mean[:, 0] = np.clip(mean[:, 0], 0.05, 0.95)
    resid = values - ctx
    tau, steps = fit_effect(x, resid, query, arch, rate, epochs)
    response = reconstruct(endpoint, mean, tau)
    if constant:
        r, s = resid.T.copy()
        common = (r @ s) / (r @ r)
        flat = reconstruct(endpoint, mean, np.full(len(tau), common), True)
        return response, flat, tau
    return (
        response,
        ctx,
        {
            "e_epoch": np.mean(early, axis=0)[0],
            "m_epoch": np.mean(early, axis=0)[1],
            "effect_epoch": np.mean(steps),
        },
    )


def fit_effect(
    x, resid, query, arch, rate, epochs=mlp.EPOCHS, *, known_zero=False, seed=653209
):
    candidates = []
    steps = []
    for k, (train, valid) in enumerate(
        KFold(3, shuffle=True, random_state=137).split(x)
    ):
        pred, epoch = fitted(
            x,
            resid,
            train,
            valid,
            np.concatenate([x, query]),
            "effect",
            arch,
            rate,
            seed + k,
            epochs,
            known_zero=known_zero,
        )
        candidates.append(pred[:, 0])
        steps.append(epoch[0])
    effect = np.mean(candidates, axis=0)
    r, s = resid.T.copy()
    if known_zero:
        tau = effect[len(x) :] - effect[: len(x)].mean()
    else:
        tau = effect[len(x) :] + r @ (s - r * effect[: len(x)]) / (r @ r)
    return tau, steps


def inputs(seed):
    n, p = 2048, 500
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, (n + 128, p), dtype=np.int8)
    a, b, c = (2 * x[:n, :3].astype(float) - 1).T
    order = rng.permutation(p)
    u = rng.random(n)
    all_cases = list(controls(seed)) + list(structural(seed))
    for meta, data in all_cases:
        law = meta["law"]
        if (
            meta["ot"] != "binary"
            or law not in LAWS
            or meta["obs"] != int(law in ("null", "confounder"))
        ):
            continue
        q = b * c
        e = 0.5 + 0.3 * (a if law == "null" else q if law == "confounder" else 0 * a)
        mu = 0.43 + 0.135 * (0.7 * a + q) if law == "confounder" else 0.38 + 0.13 * a
        delta = (
            0.12
            * (-1.0) ** seed
            * (b if law == "main" else q if law == "pair" else 0 * a)
        )
        np.testing.assert_array_equal(x[:n, order], data[0][:n])
        np.testing.assert_array_equal(u < e, data[1])
        yield law, data, e, mu + e * delta


def run(root, part, parts, stage):
    directory = root / "optimization"
    directory.mkdir(exist_ok=True)
    dev = stage == "develop"
    seeds = DEV if dev else REPLICATION
    if dev:
        configs = [(a, l) for a in ARCH for l in RATES]
    else:
        rates = json.loads((directory / "chosen.json").read_text())
        configs = [("adam", 0.003)] + [(a, rates[a]) for a in ARCH]
    for i, seed in enumerate(seeds):
        if i % parts != part:
            continue
        path = directory / f"{stage}_{seed}.jsonl"
        if path.exists():
            continue
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            for law, data, e, m in inputs(seed):
                table, t, y, _, control, effect, unit = data
                for a, l in configs:
                    arms, ctx, diag = estimate(
                        table[: len(t)], t, y, table[len(t) :], a, l
                    )
                    result = measures(arms, control, effect, unit)
                    row = dict(
                        seed=seed,
                        law=law,
                        arch=a,
                        lr=l,
                        sha=fingerprint(data),
                        prop=np.mean((ctx[:, 0] - e) ** 2),
                        outcome=np.mean((ctx[:, 1] - m) ** 2),
                        **diag,
                        **result,
                    )
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                print(stage, seed, law, flush=True)
        tmp.replace(path)


def frame(root, stage):
    import pandas as pd

    development = stage == "develop"
    seeds = DEV if development else REPLICATION
    rows = []
    for seed in seeds:
        rows.extend(read(root / f"{stage}_{seed}.jsonl"))
    df = pd.DataFrame(rows)
    configs = len(RATES) * len(ARCH) if development else 3
    if (
        len(df) != len(seeds) * len(LAWS) * configs
        or df.duplicated(["seed", "law", "arch", "lr"]).any()
        or not (df.groupby(["seed", "law"]).sha.nunique() == 1).all()
        or set(df.seed) != set(seeds)
    ):
        raise ValueError("wrong grid or unmatched studies")
    return df


def tune(root):
    target = root / "optimization"
    df = frame(target, "develop")
    dev = df.groupby(["arch", "lr"]).mse.mean()
    dev.to_csv(target / "development.csv")
    rates = {a: float(dev.loc[a].idxmin()) for a in ARCH}
    content = json.dumps(rates, sort_keys=True, indent=2) + "\n"
    path = target / "chosen.json"
    if path.exists() and path.read_text() != content:
        raise ValueError("selection changed")
    path.write_text(content)
    print("chosen", rates, flush=True)


def summary(root):
    target = root / "optimization"
    tune(root)
    df = frame(target, "replicate")
    rates = {"adam": 0.003, **json.loads((target / "chosen.json").read_text())}
    if any(float(row.lr) != rates[row.arch] for row in df.itertuples()):
        raise ValueError("rates changed")
    count = len(REPLICATION)
    draws = (
        np.random.default_rng(810).multinomial(
            count, np.full(count, 1 / count), size=5000
        )
        / count
    )
    rows = []
    for law, g in df.groupby("law"):
        ref = g[g.arch == "adam"].sort_values("seed")
        for name, sub in g.groupby("arch"):
            by = sub.sort_values("seed")
            delta = 100 * (
                np.sqrt(draws @ by.mse.to_numpy()) - np.sqrt(draws @ ref.mse.to_numpy())
            )
            lo, hi = np.quantile(delta, [0.025, 0.975])
            rows.append(
                {
                    "law": law,
                    "arch": name,
                    "lr": by.lr.iloc[0],
                    "rmse": np.sqrt(by.mse.mean()) * 100,
                    "bias": (by.pate - by.ate).mean() * 100,
                    "prop_rmse": np.sqrt(by.prop.mean()) * 100,
                    "outcome_rmse": np.sqrt(by.outcome.mean()) * 100,
                    "within": 100 * np.sqrt(by.cmse.mean()),
                    "gain": 100 * (1 - by.cmse.mean() / by["var"].mean())
                    if by["var"].mean()
                    else None,
                    "vs_adam_lo": lo,
                    "vs_adam_hi": hi,
                }
            )
    write(target / "replication.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("part", nargs="?", default=0, type=int)
    parser.add_argument("--parts", default=2, type=int)
    parser.add_argument(
        "--stage",
        choices=["develop", "tune", "replicate", "summary"],
        default="develop",
    )
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("part out of range")
    torch.set_num_threads(1)
    if args.stage == "tune":
        tune(args.root)
    elif args.stage == "summary":
        summary(args.root)
    else:
        run(args.root, args.part, args.parts, args.stage)
