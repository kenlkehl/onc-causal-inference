"""Training on other Stream C diseases, then freeze and extract once.

Contrast two disjoint sets of notes in a chart. Draw decoys from the *same*
source cohort. Optional factual supervision uses only the assigned treatment
and its outcome in auxiliary studies. The encoder never sees the decoy
group, treatment, or outcome as an input.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from oci.estimator_lab.encoder import NoteEncoder

from .history import cohorts


def source(root):
    load = lambda k: np.load(root / "train" / (k + ".npy"), mmap_mode="r")
    x, t, p = map(load, ["note_embs.fp16", "note_days.fp32", "note_offsets.int64"])
    if (
        np.diff(p).min() < 1
        or p[0] != 0
        or p[-1] != len(t)
        or len(x) != len(t)
        or not np.isfinite(t).all()
        or np.max(t) > 0
    ):
        raise ValueError("invalid training histories")
    return x, t, p


def pack(buffer, rows, limit, rng):
    """Uniformly subset long histories for training. Exports use all notes."""
    x, t, p = buffer
    start = p[rows]
    count = p[rows + 1] - start
    if limit is None:
        limit = int(count.max())
    use = np.arange(limit)[None, :] < count[:, None]
    sub = start[:, None] + np.arange(limit)[None, :]
    long = np.flatnonzero(count > limit)
    if len(long):
        if rng is None:
            raise ValueError("rng required for training subsets")
        draw = rng.random((len(long), int(count.max())), dtype=np.float32)
        draw[np.arange(draw.shape[1])[None, :] >= count[long, None]] = np.inf
        sub[long] = start[long, None] + np.argpartition(draw, limit - 1, axis=1)[:, :limit]
    sub[~use] = np.broadcast_to(start[:, None], use.shape)[~use]
    feats = x[sub]
    if not np.isfinite(feats.astype(np.float32)).all():
        raise ValueError("nonfinite embedding")
    return tuple(map(torch.from_numpy, (feats, t[sub], use)))


def batches(group, n, rng):
    deck = []
    for v in np.unique(group):
        idx = rng.permutation(np.flatnonzero(group == v))
        deck.extend(idx[i : i + n] for i in range(0, len(idx), n) if len(idx) - i >= max(3, n // 3))
    rng.shuffle(deck)
    if len(deck) == 0:
        raise ValueError("no usable training batches")
    return deck


def halves(valid):
    seeds = torch.rand(valid.shape, device=valid.device).masked_fill(~valid, 2.0)
    order = seeds.argsort(1).argsort(1)
    first = order < (valid.sum(1, keepdim=True) // 2)
    return first, valid & ~first


def objective(z1, z2):
    # Whiten each coordinate in the contrastive minibatch. This denies
    # credit for constants shared by a whole source population.
    def normalize(z):
        d = z - z.mean(0)
        return d / (d.square().mean(0) + 1e-4).sqrt()

    x, y = normalize(z1), normalize(z2)
    scores = F.normalize(x) @ F.normalize(y).T / 0.12
    match = torch.arange(len(z1), device=z1.device)
    loss = (F.cross_entropy(scores, match) + F.cross_entropy(scores.T, match)) / 2
    cross = x.T @ y / len(x)
    diagonal = cross.diagonal()
    decor = (cross.square().sum() - diagonal.square().sum()) / len(diagonal)
    return loss + 0.2 * decor + (1.0 - diagonal).square().mean(), (
        scores.argmax(-1) == match
    ).float().mean()


class FactualLoss(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.layer = nn.Linear(d, 3 * k)
        self.head = nn.Sequential(nn.Linear(d, d * 3), nn.SiLU(), nn.Linear(d * 3, 3 * k))

    def forward(self, z, data, study=None):
        a, y = data.unbind(1)
        a_log, base, effect = (self.layer(z) + self.head(z)).chunk(3, 1)
        if study is not None:
            if study.shape != (len(z),) or a.ndim != 1:
                raise ValueError("expected a single factual label and study per patient")
            a_log, base, effect = (
                v.gather(1, study.unsqueeze(-1)).squeeze(-1) for v in (a_log, base, effect)
            )
        return F.binary_cross_entropy_with_logits(a_log, a) + F.binary_cross_entropy_with_logits(
            base + (a - 0.5) * effect, y
        )


def training_arrays(src, rows, length, device, rng):
    m, d, t = len(rows), src[0].shape[1], length
    buf = (
        torch.empty(m, t, d, dtype=torch.half, device=device),
        torch.empty(m, t, device=device),
        torch.empty(m, t, dtype=torch.bool, device=device),
    )
    total = np.zeros(d)
    sq = total.copy()
    count = 0
    for start in range(0, m, 768):
        block = pack(src, rows[start : start + 768], length, rng)
        for a, b in zip(buf, block, strict=True):
            a[start : start + len(b)].copy_(b)
        v = block[0].numpy()[block[2].numpy()].astype(np.float32)
        count += len(v)
        total += v.sum(0, dtype=np.float64)
        sq += (v * v).sum(0, dtype=np.float64)
    center = total / count
    scale = np.sqrt(np.maximum(sq / count - center**2, 1e-8))
    if not buf[2].sum(1).min() >= 2:
        raise ValueError("two views need two notes per training row")
    return buf, center, scale


def train(src, rows, groups, args):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = args.device
    start = time.monotonic()
    buf, mu, sd = training_arrays(src, rows, args.notes, device, rng)
    print("packed training notes", len(rows), round(time.monotonic() - start, 1), flush=True)
    model = NoteEncoder(len(mu), args.width, args.dim).to(device)
    model.center.copy_(torch.from_numpy(mu))
    model.scale.copy_(torch.from_numpy(sd))
    pars = list(model.parameters())
    factual = None
    if args.studies is not None:
        with np.load(args.studies, allow_pickle=False) as data:
            if set(data.files) != {"rows", "a", "y"} or not np.array_equal(data["rows"], rows):
                raise ValueError("invalid factual auxiliary studies or training split")
            obs = torch.from_numpy(np.stack([data["a"], data["y"]], axis=1)).to(device)
        if not ((obs == 0) | (obs == 1)).all():
            raise ValueError("auxiliary studies require binary factual labels")
        factual = FactualLoss(args.dim, obs.shape[-1]).to(device)
        pars += list(factual.parameters())
    if factual is None and args.ssl <= 0:
        raise ValueError("need a training objective")
    optimizer = torch.optim.AdamW(pars, lr=0.002, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-4)
    history = []
    for epoch in range(args.epochs):
        stats = []
        for ids in batches(groups[rows], args.batch, rng):
            i = torch.as_tensor(ids, device=device)
            x, t, valid = (a[i] for a in buf)
            zero = torch.zeros((), device=device)
            loss, rate, bce = zero, zero, zero
            if args.ssl > 0:
                v, w = halves(valid)
                u, r = model(x, t, v), model(x, t, w)
                loss, rate = objective(u, r)
            if factual is not None:
                bce = factual(model(x, t, valid), obs[i].float())
            optimizer.zero_grad(set_to_none=True)
            (args.ssl * loss + bce).backward()
            nn.utils.clip_grad_norm_(pars, 1.0)
            optimizer.step()
            stats.append(torch.stack([loss.detach(), rate.detach(), bce.detach()]))
        schedule.step()
        vals = torch.stack(stats).mean(0).tolist()
        if not np.isfinite(vals).all():
            raise ValueError("nonfinite loss")
        print(
            epoch + 1, *[round(a, 5) for a in vals], round(time.monotonic() - start, 1), flush=True
        )
        history.append(vals)
    return model.eval(), history


@torch.inference_mode()
def export(src, model, device):
    """Encode records independently without fitting to any assessment inputs."""
    output = []
    for i in range(0, len(src[-1]) - 1, 256):
        ids = np.arange(i, min(len(src[-1]) - 1, i + 256))
        x, t, v = pack(src, ids, None, None)
        output.append(model(x.to(device), t.to(device), v.to(device)).cpu().numpy())
    z = np.vstack(output)
    if not np.isfinite(z).all():
        raise ValueError("invalid features")
    return z


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=49551)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--notes", type=int, default=32)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--studies", type=Path)
    p.add_argument("--ssl", type=float, default=1.0)
    p.add_argument("--memory", type=float, default=0.14)
    a = p.parse_args()
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.memory)
    torch.set_num_threads(1)
    src = source(a.root)
    _, groups, keep, _ = cohorts(a.root)
    rows = np.flatnonzero(keep)
    model, history = train(src, rows, groups, a)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    model.save(a.out.with_suffix(".pt"))
    net = NoteEncoder.load(a.out.with_suffix(".pt"), a.device)
    z = export(src, net, a.device)
    np.save(a.out.with_suffix(".npy"), z)
    stats = {
        "epochs": history,
        "settings": vars(a),
        "training_rows": len(rows),
        "sd": z[keep].std(0).tolist(),
    }
    a.out.with_suffix(".json").write_text(
        json.dumps(stats, default=str, allow_nan=False, indent=2) + "\n"
    )
    print("saved", z.shape, "minimum training SD", min(stats["sd"]), flush=True)


if __name__ == "__main__":
    main()
