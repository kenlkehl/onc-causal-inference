"""Learn linear text directions that recur across independent note subsets.

Each individual contributes two disjoint sets of pretreatment notes.
Only the auxiliary training patients are used for the covariance, rotation
and scaling. The same frozen map processes a full chart at prediction.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.lexical import LexicalEncoder, Vocabulary
from oci.estimator_lab.orient import signature

from .history import cohorts
from .train_text import blocks


def covariance(root, lex, device):
    """Cross-products normalized by training data, with source means removed."""
    _, ix, keep, _ = cohorts(root)
    d = Vocabulary.load(lex / "vocab.npz").dimension
    n = int(keep.sum())
    groups = {g: j for j, g in enumerate(np.unique(ix[keep]))}
    nobs = torch.zeros(d, device=device, dtype=torch.float64)
    total = torch.zeros_like(nobs)
    sq = torch.zeros_like(nobs)
    m = torch.zeros(len(groups), d, device=device)
    size = torch.zeros(len(groups), 1, device=device)
    for rows, x in blocks(root, lex, True):
        vals = torch.tensor(x[:, 1:].copy(), device=device, dtype=torch.float32).flatten(0, 1)
        nobs += torch.isfinite(vals).sum(0)
        vals.nan_to_num_()
        total += vals.sum(0)
        sq += vals.square().sum(0)
    center = total / nobs.clamp_min(1)
    scale = (sq / nobs.clamp_min(1) - center.square()).clamp_min(1.0e-4).sqrt()
    center = center.float()
    scale = scale.float()
    same = torch.zeros(d, d, device=device)
    cross = torch.zeros_like(same)
    for rows, x in blocks(root, lex, True):
        t = torch.tensor(x[:, 1:].copy(), device=device, dtype=torch.float32)
        z = ((t - center) / scale).nan_to_num_().clamp_(-6.0, 6.0)
        u = z.flatten(0, 1)
        j = groups[ix[rows[0]]]
        m[j] += u.sum(0)
        size[j] += len(u)
        same.addmm_(u.T, u, alpha=0.5 / n)
        cross.addmm_(z[:, 0].T, z[:, 1], alpha=1.0 / n)
    means = m.T @ (m / size) / (2 * n)
    same = 0.5 * (same + same.T) - means
    cross = 0.5 * (cross + cross.T) - means
    return same, cross, center, scale


def eigen(same, cross, width, ridge, seed=79002, steps=20):
    """Solve the regularized symmetric generalized eigenproblem by iteration."""
    torch.manual_seed(seed)
    d = len(same)
    if ridge <= 0.0 or not 0 < width <= d:
        raise ValueError("invalid regularization or dimension")
    reg = same.clone()
    reg.diagonal().add_(ridge)
    chol = torch.linalg.cholesky(reg)

    # The eigenvalues of the unshifted problem lie in [-1, 1].
    # Shift so the largest positive ones dominate independent of sign.
    def apply(q):
        unwhite = torch.linalg.solve_triangular(chol.T, q, upper=True)
        return torch.linalg.solve_triangular(chol, cross @ unwhite, upper=False)

    q = torch.randn((d, min(2 * width + 48, d)), device=same.device, dtype=same.dtype)
    for i in range(steps):
        q = torch.linalg.qr(apply(q) + 0.3 * q).Q
    small = q.T @ apply(q)
    ev, vec = torch.linalg.eigh(0.5 * (small + small.T))
    axes = torch.linalg.solve_triangular(chol.T, q @ vec[:, -width:].flip(1), upper=True)
    return axes, ev[-width:].flip(0)


def package(vocab, axes, center, scale):
    """Represent a linear map exactly in the same deployment class."""
    k = axes.shape[1]
    net = LexicalEncoder(vocab, k, k, 0.0)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.project.weight.copy_(torch.tensor(axes.T))
        net.direct.weight.copy_(torch.eye(k))
        net.center.copy_(torch.as_tensor(center))
        net.scale.copy_(torch.as_tensor(scale))
    return net.eval()


@torch.inference_mode()
def prepare(opts):
    start = time.monotonic()
    torch.set_num_threads(1)
    _, _, keep, groups = cohorts(opts.root)
    vocab = Vocabulary.load(opts.lex / "vocab.npz")
    same, cross, center, scale = covariance(opts.root, opts.lex, opts.device)
    print("moments", len(same), round(time.monotonic() - start, 1), flush=True)
    for ridge in opts.ridge:
        axes, ev = eigen(same, cross, max(opts.dims), ridge)
        print(ridge, ev[0].item(), ev[-1].item(), round(time.monotonic() - start, 1), flush=True)
        v = (same @ axes).cpu().numpy()
        for k in opts.dims:
            rotation = signature(v[:, :k], metric=opts.metric)
            mat = axes[:, :k].cpu().numpy() @ rotation
            net = package(vocab, mat, center.cpu(), scale.cpu())
            name = f"repeat_{ridge:g}_{k}_{opts.metric}"
            net.save(opts.out / (name + ".pt"))
            net.to(opts.device)
            result = np.full((len(keep), k), np.nan, np.float32)
            for training in [True, False]:
                for ids, x in blocks(opts.root, opts.lex, training):
                    result[ids] = (
                        net(torch.from_numpy(x[:, 0].copy()).to(opts.device)).cpu().numpy()
                    )
            good = np.r_[np.flatnonzero(keep), np.concatenate(list(groups.values()))]
            if not np.isfinite(result[good]).all():
                raise ValueError("invalid embeddings")
            np.save(opts.out / (name + ".npy"), result)
            print(name, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--lex", type=Path, default=Path("lab/lex"))
    p.add_argument("--out", type=Path, default=Path("lab/history"))
    p.add_argument("--ridge", nargs="+", type=float, default=[0.5])
    p.add_argument("--dims", nargs="+", type=int, default=[64, 96])
    p.add_argument("--metric", default="logcosh")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.16)
    prepare(a)
