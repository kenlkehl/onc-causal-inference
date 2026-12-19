"""Unsupervised directions favored by variation beyond background language."""

from dataclasses import dataclass

import numpy as np
import torch

from oci.estimator_lab.orient import rotate


@dataclass(frozen=True)
class Directions:
    center: np.ndarray
    transform: np.ndarray

    def apply(self, x):
        if (
            x.ndim != 2
            or x.shape[1] != len(self.center)
            or not np.isfinite(x).all()
            or x.min() < 0
        ):
            raise ValueError("invalid word frequencies")
        return ((x - self.center) @ self.transform).astype(np.float32)


@torch.no_grad()
def fit(train, background, *, width=64, floor=0.1, seed=857994, device="cpu"):
    """Variance-relative PCA and two rotations of exactly the same subspace."""
    if (
        train.ndim != 2
        or train.shape[1:] != background.shape
        or not np.isfinite(train).all()
        or not np.isfinite(background).all()
        or floor <= 0
        or width < 1
        or min(train.shape) <= width
        or train.min() < 0
        or background.min() < 0
    ):
        raise ValueError(
            "need enough complete context histories and background variances"
        )
    ctx = torch.as_tensor(train, dtype=torch.float32, device=device)
    center = ctx.mean(0)
    offset = torch.as_tensor(background, dtype=ctx.dtype, device=ctx.device)
    scale = (offset + floor * floor).rsqrt()
    z = (ctx - center) * scale
    gpu = [ctx.device.index or 0] if ctx.device.type == "cuda" else []
    with torch.random.fork_rng(devices=gpu):
        torch.random.default_generator.manual_seed(seed)
        if gpu:
            with torch.cuda.device(ctx.device):
                torch.cuda.manual_seed(seed)
        _, s, u = torch.pca_lowrank(
            z, q=min(min(z.shape), width + 24), center=False, niter=5
        )
    if s[width - 1] <= s.max() * 1.0e-5:
        raise ValueError("not enough variable directions")
    subspace = u[:, :width]
    x = z @ subspace
    gram = (x.T @ x / len(x)).double().cpu().numpy()
    d, w = np.linalg.eigh(gram)
    if d.min() <= max(d.max() * 1.0e-9, 1.0e-12):
        raise ValueError("low numerical rank")
    white = (w / np.sqrt(d)) @ w.T
    basis = (scale[:, None] * subspace).cpu().numpy() @ white
    patients = x.cpu().numpy() @ white
    # Rows of these loadings are the standardized directions associated
    # with individual expressions. A repeated phrase may be very specific
    # even when it is documented only once per patient.
    corr = (z.T @ x / len(z)).cpu().numpy() @ white
    order = np.argsort(-np.linalg.norm(corr, axis=1), kind="stable")[:3072]
    load = corr[order]
    # Compress unusually large loadings before the sparse rotation so
    # that common groups of words do not determine every direction.
    load = load / np.sqrt(
        np.maximum(1.0e-7, np.linalg.norm(load, axis=1, keepdims=True))
    )
    result = {}
    for key, features, metric in [
        ("patient", patients, "logcosh"),
        ("phrase", load, "fourth"),
    ]:
        q = rotate(features, iterations=60, seed=seed, metric=metric)
        result[key] = Directions(center.cpu().numpy(), (basis @ q).astype(np.float32))
    return result
