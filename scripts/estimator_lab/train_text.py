"""Train a dense encoder on unlabeled lexical data and/or factual auxiliary studies."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from oci.estimator_lab.lexical import LexicalEncoder, Vocabulary

from .history import CHECK, DEVELOP, cohorts
from .pretrain import FactualLoss, batches, objective


def blocks(root, lex, training):
    m, ix, keep, groups = cohorts(root)
    if training:
        index = {m["cohorts"][i]["cohort"]: np.flatnonzero(ix == i) for i in np.unique(ix[keep])}
    else:
        index = {key: groups[key] for key in DEVELOP + CHECK}
    for key, ids in index.items():
        x = np.load(lex / (key + ".npy"), mmap_mode="r")
        if len(ids) != len(x) or not np.all(np.diff(ids) == 1):
            raise ValueError("inconsistent rows")
        for i in range(0, len(ids), 512):
            yield ids[i : i + 512], x[i : i + 512]


@torch.no_grad()
def inputs(net, rows, args, *, number_mask=False):
    device = net.center.device
    extra = args.ssl > 0 or args.reconstruct > 0
    channels = 3 if extra else 1
    out = torch.empty(
        (len(rows), channels, net.vocab.dimension), dtype=torch.float16, device=device
    )
    total = torch.zeros_like(net.center, dtype=torch.float64)
    ss = total.clone()
    n = total.clone()
    start = 0
    for ids, x in blocks(args.root, args.lex, True):
        if not np.array_equal(rows[start : start + len(x)], ids):
            raise ValueError("training index and block order disagree")
        t = torch.from_numpy(x[:, :channels].copy()).to(device)
        out[start : start + len(x)] = t
        full = t[:, 0].float()
        n += torch.isfinite(full).sum(0)
        full.nan_to_num_()
        total += full.sum(0)
        ss += full.square().sum(0)
        start += len(x)
    if start != len(rows) or not torch.all(n > 0):
        raise ValueError("missing rows or columns")
    mean = total / n
    sd = (ss / n - mean.square()).clamp_min(1.0e-4).sqrt()
    net.center.copy_(mean)
    net.scale.copy_(sd)
    if number_mask:
        offset = len(net.vocab.words) + net.vocab.recent
        present = (out[:, :, offset:-4:5] > 0).contiguous()
    for t in out.split(512):
        t.copy_(net.standardize(t))
    return (out, present) if number_mask else out


def train(opts):
    t0 = time.monotonic()
    torch.manual_seed(opts.seed)
    rng = np.random.default_rng(opts.seed)
    device = opts.device
    _, cohort, keep, _ = cohorts(opts.root)
    rows = np.flatnonzero(keep)
    vocab = Vocabulary.load(opts.lex / "vocab.npz")
    net = LexicalEncoder(vocab, opts.dim, opts.hidden, opts.dropout).to(device)
    obs = study = None
    pars = list(net.parameters())
    if opts.studies is not None:
        with np.load(opts.studies, allow_pickle=False) as data:
            if set(data.files) not in (
                {"rows", "a", "y"},
                {"rows", "a", "y", "study"},
            ) or not np.array_equal(data["rows"], rows):
                raise ValueError("invalid study records")
            obs = torch.tensor(np.stack([data["a"], data["y"]], axis=1), device=device)
            if "study" in data.files:
                index = data["study"]
                tasks = np.unique(index)
                if (
                    index.dtype.kind != "i"
                    or index.shape != rows.shape
                    or not np.array_equal(tasks, np.arange(len(tasks)))
                    or obs.shape != (len(rows), 2)
                ):
                    raise ValueError("invalid single-study data")
                study = torch.as_tensor(index, device=device, dtype=torch.long)
            elif obs.ndim != 3 or len(obs) != len(rows):
                raise ValueError("invalid panel data")
        if not ((obs == 0) | (obs == 1)).all():
            raise ValueError("factual labels must be binary")
        head = FactualLoss(opts.dim, obs.shape[-1] if study is None else len(tasks)).to(device)
        pars.extend(head.parameters())
    if opts.reconstruct > 0:
        decode = nn.Sequential(nn.LayerNorm(opts.dim), nn.Linear(opts.dim, vocab.dimension)).to(
            device
        )
        pars.extend(decode.parameters())
    buf = inputs(net, rows, opts)
    print("ready", buf.shape, round(time.monotonic() - t0, 2), flush=True)
    optimizer = torch.optim.AdamW(pars, lr=opts.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, opts.epochs, eta_min=0.08 * opts.lr
    )
    history = []
    zero = torch.zeros((), device=device)
    for epoch in range(opts.epochs):
        stats = []
        for group in batches(cohort[rows], opts.batch, rng):
            idx = torch.as_tensor(group, device=device)
            x = buf[idx].float()
            loss, acc, bce, rec = zero, zero, zero, zero
            if opts.ssl > 0 or opts.reconstruct > 0:
                z, w = net.latent(x[:, 1]), net.latent(x[:, 2])
                if opts.ssl > 0:
                    loss, acc = objective(z, w)
                if opts.reconstruct > 0:
                    rec = (F.mse_loss(decode(z), x[:, 2]) + F.mse_loss(decode(w), x[:, 1])) / 2
            if obs is not None:
                bce = head(
                    net.latent(x[:, 0]), obs[idx].float(), None if study is None else study[idx]
                )
            final = bce * opts.supervision + loss * opts.ssl + rec * opts.reconstruct
            optimizer.zero_grad(set_to_none=True)
            final.backward()
            nn.utils.clip_grad_norm_(pars, 1.0)
            optimizer.step()
            stats.append(torch.stack([loss.detach(), acc.detach(), bce.detach(), rec.detach()]))
        scheduler.step()
        values = torch.stack(stats).mean(0).tolist()
        if not np.isfinite(values).all():
            raise ValueError("loss diverged")
        history.append(values)
        print(
            epoch + 1, *[round(u, 6) for u in values], round(time.monotonic() - t0, 1), flush=True
        )
    net.eval().save(opts.out.with_suffix(".pt"))
    opts.out.with_suffix(".json").write_text(
        json.dumps(
            {"settings": vars(opts), "training": len(rows), "trace": history}, default=str, indent=2
        )
        + "\n"
    )


@torch.inference_mode()
def export(opts):
    net = LexicalEncoder.load(opts.out.with_suffix(".pt"), opts.device)
    _, _, keep, groups = cohorts(opts.root)
    result = np.full((len(keep), net.direct.out_features), np.nan, np.float32)
    for training in [True, False]:
        for rows, x in blocks(opts.root, opts.lex, training):
            if not np.all(keep[rows] == training):
                raise ValueError("row leakage")
            result[rows] = net(torch.from_numpy(x[:, 0].copy()).to(opts.device)).cpu().numpy()
    expected = np.concatenate([np.flatnonzero(keep), *groups.values()])
    if not np.isfinite(result[expected]).all():
        raise ValueError("nonfinite features")
    np.save(opts.out.with_suffix(".npy"), result)
    print("saved", result.shape, "minimum training SD", result[keep].std(0).min(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--lex", type=Path, default=Path("lab/lex"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--studies", type=Path)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.22)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=82292)
    p.add_argument("--supervision", type=float, default=1.0)
    p.add_argument("--ssl", type=float, default=0.0)
    p.add_argument("--reconstruct", type=float, default=0.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--memory", type=float, default=0.16)
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--train-only", action="store_true")
    a = p.parse_args()
    if not (a.ssl or a.reconstruct or a.studies or a.export_only):
        p.error("provide at least one objective")
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.memory)
    torch.set_num_threads(1)
    if not a.export_only:
        train(a)
    if not a.train_only:
        export(a)
