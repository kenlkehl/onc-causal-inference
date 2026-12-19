"""Self-supervised reading of numeric cues and concurrent records.

Learn patient states from raw note strings. Auxiliary events can help
train the encoder. Only note strings and times reach its forward method.
No generated intervention data, names from the documented table or roles
are consumed.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from oci.estimator_lab.lexical import LexicalEncoder, Vocabulary

from .history import cohorts
from .pretrain import batches
from .train_text import export, inputs


def event_targets(path, rows):
    """Fit scale only on observed auxiliary patients. Suppress duplicate channels."""
    raw = np.load(path, mmap_mode="r")[rows].astype(np.float32)
    use = np.isfinite(raw).mean(0) > 0.02
    observed = raw[:, use]
    center = np.nanmean(observed, axis=0)
    scale = np.nanstd(observed, axis=0)
    valid = (scale > 1.0e-6) & np.isfinite(scale)
    z = ((observed[:, valid] - center[valid]) / scale[valid]).clip(-5, 5)
    m = np.isfinite(z).mean(0)
    z0 = np.nan_to_num(z, nan=0.0)
    norms = np.linalg.norm(z0, axis=0)
    x = z0 / np.maximum(norms, 1.0e-7)
    corr = x.T @ x
    similar = 1.0 / np.maximum((np.abs(corr) ** 6).sum(1), 1.0)
    weights = similar / np.maximum(m, 0.2)
    return z.astype(np.float16), weights / weights.mean()


def calculate_event_loss(pred, y, weights):
    seen = y.isfinite()
    mass = weights * seen
    return (mass * (pred - y.nan_to_num()).square()).sum() / mass.sum().clamp_min(1.0e-6)


def numbers(x, vocab):
    cols = x[:, len(vocab.words) + vocab.recent : -4].reshape(len(x), -1, 5)
    return cols[:, :, 1:].reshape(len(x), -1)


def train(opts):
    t0 = time.monotonic()
    torch.manual_seed(opts.seed)
    rng = np.random.default_rng(opts.seed)
    device = opts.device
    _, cohort, keep, _ = cohorts(opts.root)
    rows = np.flatnonzero(keep)
    vocab = Vocabulary.load(opts.lex / "vocab.npz")
    net = LexicalEncoder(vocab, opts.dim, opts.hidden, opts.dropout).to(device)
    pars = list(net.parameters())
    language = nn.Sequential(nn.LayerNorm(opts.dim), nn.Linear(opts.dim, vocab.dimension)).to(
        device
    )
    pars.extend(language.parameters())
    if opts.events is not None:
        event_y, ew = event_targets(opts.events, rows)
        events = torch.tensor(event_y, device=device)
        weights = torch.tensor(ew, device=device, dtype=torch.float32)
        head = nn.Sequential(nn.LayerNorm(opts.dim), nn.Linear(opts.dim, len(weights))).to(device)
        pars.extend(head.parameters())
    opts.ssl = 0.0
    opts.reconstruct = 1.0
    buf, mask = inputs(net, rows, opts, number_mask=True)
    print("inputs", buf.shape, round(time.monotonic() - t0, 2), flush=True)
    optimizer = torch.optim.AdamW(pars, lr=0.001, weight_decay=0.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, opts.epochs, eta_min=8.0e-5)
    trace = []
    labels_start = len(vocab.words) + vocab.recent
    for epoch in range(opts.epochs):
        stats = []
        for batch in batches(cohort[rows], opts.batch, rng):
            ix = torch.as_tensor(batch, device=device)
            y = buf[ix].float()
            src = torch.cat([y[:, 1], y[:, 2]])
            dst = torch.cat([y[:, 2], y[:, 1]])
            full = y[:, 0]
            # Denoise number values from noisy views and the dropped-out
            # complete record. Recover other words from the opposite view.
            hidden = net.latent(torch.cat([src, full]))
            z = language(hidden)
            n = len(src)
            loss_word = F.mse_loss(z[:n, :labels_start], dst[:, :labels_start])
            truth = numbers(torch.cat([dst, full]), vocab)
            observed = mask[ix]
            active = torch.cat([observed[:, 2], observed[:, 1], observed[:, 0]]).repeat_interleave(
                4, dim=1
            )
            loss_num = (
                (numbers(z, vocab) - truth).square() * active
            ).sum() / active.sum().clamp_min(1.0)
            loss_event = loss_word.new_zeros(())
            if opts.events is not None:
                loss_event = calculate_event_loss(head(hidden[n:]), events[ix].float(), weights)
            final = opts.text * loss_word + opts.numeric * loss_num + loss_event
            optimizer.zero_grad(set_to_none=True)
            final.backward()
            nn.utils.clip_grad_norm_(pars, 1.0)
            optimizer.step()
            stats.append(torch.stack([v.detach() for v in (loss_word, loss_num, loss_event)]))
        schedule.step()
        value = torch.stack(stats).mean(0).tolist()
        if not np.isfinite(value).all():
            raise ValueError("training failed")
        trace.append(value)
        print(epoch + 1, *[round(u, 5) for u in value], round(time.monotonic() - t0, 1), flush=True)
    net.eval().save(opts.out.with_suffix(".pt"))
    opts.out.with_suffix(".json").write_text(
        json.dumps({"settings": vars(opts), "trace": trace}, indent=2, default=str) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--lex", type=Path, default=Path("lab/lex"))
    p.add_argument("--events", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--text", type=float, default=0.3)
    p.add_argument("--numeric", type=float, default=0.3)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=988124)
    a = p.parse_args()
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.17)
    torch.set_num_threads(1)
    train(a)
    export(a)
