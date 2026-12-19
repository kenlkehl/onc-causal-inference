"""A per-study, two-stage neural R-learner with no access to oracle labels.

See docs/pfn_estimator_mlp_design_2026-12-18.md. This module uses the same
context-only preprocessing and imputation as the explicit comparators.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold, StratifiedKFold
from torch import nn

from oci.evaluation.reference_features import reference_matrices

from .classical import impute, measures, reconstruct, study_inputs
from .run import digest_file

METHODS = ("mlp_constant", "mlp_r")
EPOCHS = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48)


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)


def model(p, d, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(p, 64),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(32, d),
    )
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def tune(net, x, labels, train_loss, evaluate, checkpoints):
    """Accept each head's best epoch on a separate context validation subset."""
    if checkpoints[0] != 0:
        raise ValueError("missing constant baseline")
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01, fused=True)
    best = [float("inf")] * net[-1].out_features
    epochs = [None] * len(best)
    weights = [None] * len(best)
    for epoch in range(checkpoints[-1] + 1):
        if epoch:
            net.train()
            for batch in torch.randperm(len(x)).split(256):
                opt.zero_grad(set_to_none=True)
                loss = train_loss(net(x[batch]), labels[batch])
                loss.backward()
                opt.step()
        if epoch in checkpoints:
            net.eval()
            with torch.no_grad():
                errors = evaluate(net)
            if not torch.isfinite(errors).all():
                raise ValueError("numerical failure in validation")
            for k, error in enumerate(errors.tolist()):
                if error < best[k]:
                    best[k] = error
                    epochs[k] = epoch
                    weights[k] = copy.deepcopy(net.state_dict())
    return weights, epochs


def fit_nuisance_fold(
    train, binary, x, xval, labels, valid, apply, checkpoints, fold_seed
):
    offset = train.mean(0)
    offset[0] = torch.logit(offset[0], eps=1e-5)
    if binary:
        offset[1] = torch.logit(offset[1], eps=1e-5)
    scale = max(float(train[:, 1].std(unbiased=False)), 1e-6)

    def predict(g):
        tscore, yscore = (g + offset).T
        response = yscore.sigmoid() if binary else offset[1] + scale * g[:, 1]
        return torch.stack([tscore.sigmoid(), response], dim=1)

    def objective(g, z):
        if binary:
            return F.binary_cross_entropy_with_logits(g + offset, z)
        return F.binary_cross_entropy_with_logits(
            g[:, 0] + offset[0], z[:, 0]
        ) + 0.5 * F.mse_loss(g[:, 1], (z[:, 1] - offset[1]) / scale)

    def evaluate(net):
        return ((predict(net(xval)) - labels[valid]) ** 2).mean(0)

    net = model(x.shape[1], 2, fold_seed)
    weights, best = tune(net, x, train, objective, evaluate, checkpoints)
    preds = []
    with torch.no_grad():
        for col, state in enumerate(weights):
            net.load_state_dict(state)
            preds.append(predict(net(apply))[:, col].numpy())
    out = np.column_stack(preds)
    return out, best


def fit_effect_fold(
    r, s, fit, valid, known_zero, xval, x, apply, checkpoints, fold_seed
):
    vals = tensor(np.column_stack([r, s]))
    train = vals[fit]
    rv, sv = vals[valid].T
    intercept = 0.0 if known_zero else float((r[fit] @ s[fit]) / (r[fit] @ r[fit]))
    scale = max(float(np.sqrt(np.mean(s[fit] ** 2) / np.mean(r[fit] ** 2))), 1e-6)

    def objective(g, z):
        return F.mse_loss(z[:, 0] * g[:, 0], (z[:, 1] - z[:, 0] * intercept) / scale)

    def evaluate(net):
        trial = net(xval)[:, 0] * scale + intercept
        if known_zero:
            trial = trial - net(x)[:, 0].mean() * scale
        return ((sv - rv * trial) ** 2).mean().reshape(1)

    net = model(x.shape[1], 1, fold_seed)
    weights, best = tune(net, x, train, objective, evaluate, checkpoints)
    net.load_state_dict(weights[0])
    with torch.no_grad():
        pred = net(apply)[:, 0].double().numpy() * scale + intercept
    return pred, best


def nuisance(raw, t, y, event, query, endpoint, checkpoints=EPOCHS, seed=624506):
    # Split within each fold's complement for stopping. The held outcomes,
    # including their censoring indicators, are used only in residuals.
    splits = StratifiedKFold(
        n_splits=min(3, int(t.sum()), int(len(t) - t.sum())),
        shuffle=True,
        random_state=41,
    )
    held_pred = np.empty((len(t), 2))
    q_pred = []
    observed = np.empty(len(t))
    epochs = []
    binary = endpoint == "binary"
    for k, (other, held) in enumerate(splits.split(raw, t)):
        shuffle = np.random.default_rng(seed + k)
        valid, fit = np.split(shuffle.permutation(other), [max(1, len(other) // 5)])
        work = impute(y, event, t, fit)
        observed[held] = work[held]
        rows = np.concatenate([raw[valid], raw[held], query])
        xx, yy = reference_matrices(raw[fit], rows, 10.0)
        x = tensor(xx)
        xval, apply = tensor(yy).split([len(valid), len(held) + len(query)])
        labels = tensor(np.column_stack([t, work]))
        train = labels[fit]
        fold_seed = seed + k
        out, best = fit_nuisance_fold(
            train, binary, x, xval, labels, valid, apply, checkpoints, fold_seed
        )
        epochs.append(best)
        held_pred[held] = out[: len(held)]
        q_pred.append(out[len(held) :])
    average = np.mean(q_pred, axis=0, dtype=np.float64)
    average[:, 0] = np.clip(average[:, 0], 0.05, 0.95)
    held_pred[:, 0] = np.clip(held_pred[:, 0], 0.05, 0.95)
    residual_t = t - held_pred[:, 0]
    residual_y = observed - held_pred[:, 1]
    return residual_t, residual_y, average, epochs


def effect(raw, r, s, query, *, known_zero=False, seed=653209, checkpoints=EPOCHS):
    """Cross-validated R regression. r and s are out-of-fold residuals.

    With known_zero=True use the known population intercept and no fitted
    common effect. This switch is exclusively for the symmetric oracle design.
    """
    estimates = []
    epochs = []
    rows = np.concatenate([raw, query])
    for k, (fit, valid) in enumerate(
        KFold(n_splits=3, shuffle=True, random_state=137).split(raw)
    ):
        xx, yy = reference_matrices(raw[fit], rows, 10.0)
        x = tensor(xx)
        apply = tensor(yy)
        xval = apply[valid]
        fold_seed = seed + k
        pred, best = fit_effect_fold(
            r, s, fit, valid, known_zero, xval, x, apply, checkpoints, fold_seed
        )
        epochs.append(best[0])
        estimates.append(pred)
    values = np.mean(estimates, axis=0)
    ctx, future = values[: len(r)], values[len(r) :]
    if known_zero:
        return future - ctx.mean(), epochs
    return future + (r @ (s - r * ctx)) / (r @ r), epochs


def predict(raw, t, y, event, query, endpoint, checkpoints=EPOCHS):
    t = t.astype(float)
    y = y.astype(float)
    r, s, arms, nepochs = nuisance(raw, t, y, event, query, endpoint, checkpoints)
    a = (r @ s) / (r @ r)
    tau, tepochs = effect(raw, r, s, query, checkpoints=checkpoints)
    means = {
        "mlp_constant": reconstruct(endpoint, arms, np.full(len(query), a), True),
        "mlp_r": reconstruct(endpoint, arms, tau),
    }
    return (
        means,
        {
            "nuisance_epochs": nepochs,
            "effect_epochs": tepochs,
            "prop_brier": np.mean(r**2),
            "residual_mse": np.mean(s**2),
            "common": a,
        },
        tau,
    )


def fit(root, index, parts):
    start = time.monotonic()
    folder = root / "mlp"
    folder.mkdir(exist_ok=True)
    path = folder / f"scores_{index}_{parts}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    old = []
    if tmp.exists():
        old = [json.loads(v) for v in tmp.read_text().split("\n")[:-1]]
        tmp.write_text("".join(json.dumps(v) + "\n" for v in old))
    script = digest_file(__file__)
    count = 0
    with tmp.open("a") as f:
        for i, (meta, data) in enumerate(study_inputs(root)):
            if i % parts != index:
                continue
            count += 1
            if count <= len(old):
                record = old[count - 1]
                if (
                    record["sha"] != meta["sha"]
                    or record["script"] != script
                    or record["case_id"] != i
                ):
                    raise ValueError("different recovery inputs")
                continue
            x, t, y, event, control, truth, unit = data
            print(
                "case",
                i,
                meta["ot"],
                meta["panel"],
                len(t),
                x.shape[1],
                round(time.monotonic() - start, 1),
                flush=True,
            )
            out, diag, tau = predict(x[: len(t)], t, y, event, x[len(t) :], meta["ot"])
            result = {k: measures(v, control, truth, unit) for k, v in out.items()}
            after = out["mlp_r"][:, 1] - out["mlp_r"][:, 0]
            diag["clipped"] = int((abs(after - tau) > 1.0e-8).sum())
            diag["raw_mse"] = np.mean(((tau - truth) / unit) ** 2)
            diag["raw_cmse"] = np.var((tau - truth) / unit)
            row = dict(meta, case_id=i, script=script, results=result, diagnostics=diag)
            f.write(json.dumps(row, allow_nan=False, default=lambda z: z.item()) + "\n")
            f.flush()
    if count != len(range(index, 1452, parts)) or len(old) > count:
        raise ValueError("bad case count")
    tmp.replace(path)
    print("done", count, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=4)
    args = p.parse_args()
    if not 0 <= args.part < args.parts:
        p.error("expected part in range")
    torch.set_num_threads(1)
    fit(args.root, args.part, args.parts)
