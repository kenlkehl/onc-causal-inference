"""Learn feature directions from isolated changes to unlabeled input histories.

Changes are computed for the frozen full text convolution. Reusing unchanged
states gives the same answers (up to rounding) as changing one phrase or
removing one note, and reading each complete modified history again.
"""

from dataclasses import dataclass

import numpy as np
import torch

from oci.note_learning.full_text import HALO, segment_sum, statistics


@dataclass(frozen=True)
class Changes:
    patient: torch.Tensor
    note: torch.Tensor
    # Ordinal of first changed token within its note, -1 for removing it.
    start: torch.Tensor
    delta: torch.Tensor


def _contributions(net, by_note, days):
    source = net.window_norm(statistics(by_note))
    clock = torch.log1p(-days)[:, None]
    logits, value = net.notes(torch.cat([source, clock], 1)).chunk(2, dim=-1)
    w = logits.clamp(-9.0, 9.0).exp()
    return torch.cat((w, w * value), dim=1)


def _windows(batch, span):
    """Left and right context extends to twice the convolution radius.

    A change to a center token affects outputs up to one radius away.
    Computing those outputs requires their own halo even across tile edges.
    """
    plain = batch.tokens[:, HALO:-HALO]
    device = plain.device
    width = plain.shape[1]
    if span <= 0 or width % span:
        raise ValueError("interventions must partition a tile exactly")
    occupied = plain.ne(0).reshape(-1, span).sum(1)
    origins = torch.arange(len(occupied), device=device) * span
    tiles = origins // width
    doc = batch.segment[tiles]
    length = segment_sum(occupied[:, None], doc, len(batch.days))[:, 0]
    use = (occupied > 0) & (occupied < length[doc])
    start = origins[use]
    note = doc[use]
    ix = start[:, None] + torch.arange(-2 * HALO, span + 2 * HALO, device=device)
    pos = ix.clamp(0, plain.numel() - 1)
    valid = (ix == pos) & (batch.segment[pos // width] == note[:, None])
    patches = plain.reshape(-1)[pos].masked_fill(~valid, 0)
    counts = torch.bincount(batch.segment, minlength=len(batch.days))
    base = (counts.cumsum(0) - counts) * width
    return patches, note, start - base[note]


@torch.inference_mode()
def modify(net, batch, *, span=8, block=4096):
    if net.training or block < 1:
        raise ValueError("use a frozen reader and positive block size")
    chunks = torch.cat([net.tiles(b) for b in batch.tokens.split(block)])
    by_note = segment_sum(chunks, batch.segment, len(batch.days))
    components = _contributions(net, by_note, batch.days)
    # A complete note can account for almost all attention on a dimension.
    # Sum in double precision before subtracting that same contribution.
    sums = torch.zeros(
        (batch.n, components.shape[1]), dtype=torch.float64, device=by_note.device
    )
    sums.index_add_(0, batch.owner, components.double())
    reference = net.patient(statistics(sums.float()))

    def changed(idx, new):
        owner = batch.owner[idx]
        total = sums[owner] - components[idx].double()
        if new is not None:
            total = total + new.double()
        return net.patient(statistics(total.float())) - reference[owner]

    counts = torch.bincount(batch.owner, minlength=batch.n)
    excluded = torch.where(counts[batch.owner] > 1)[0]
    notes = Changes(
        batch.owner[excluded],
        excluded,
        torch.full_like(excluded, -1),
        changed(excluded, None),
    )
    patches, note, position = _windows(batch, span)
    shifts = []
    for start in range(0, len(note), block):
        sl = slice(start, start + block)
        idx = note[sl]
        original = patches[sl]
        masked = original.clone()
        masked[:, 2 * HALO : 2 * HALO + span] = 0
        # All other local responses are identical at every position.
        after = by_note[idx] + (net.tiles(masked) - net.tiles(original))
        shifts.append(changed(idx, _contributions(net, after, batch.days[idx])))
    delta = torch.cat(shifts) if shifts else reference[:0]
    spans = Changes(batch.owner[note], note, position, delta)
    return reference, spans, notes


def select(changes, basis, patients, limit):
    """Retain the largest changes per patient using the *presented* features."""
    if (
        basis.ndim != 2
        or basis.shape[0] != changes.delta.size(1)
        or patients < 1
        or limit < 1
    ):
        raise ValueError("unmatched projection")
    mapped = changes.delta @ basis
    norm = torch.linalg.vector_norm(mapped, dim=-1)
    rows = changes.patient
    count = torch.bincount(rows, minlength=patients).cpu().tolist()
    parts = []
    for sub, values in zip(norm.split(count), mapped.split(count), strict=True):
        parts.append(values[torch.topk(sub, min(len(sub), limit), sorted=True).indices])
    out = torch.cat(parts)
    return out.cpu().numpy(), np.minimum(count, limit)


def fourth(x, *, device="cpu", steps=60, seed=92711):
    """Find an orthogonal basis concentrating the energy of small changes."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or min(x.shape) < 2 or steps < 1 or not np.isfinite(x).all():
        raise ValueError("invalid normalized observations")
    # The initialization depends on observations alone. A rotation of the
    # columns rotates the starting basis exactly when the sample has full rank.
    rng = np.random.default_rng(seed)
    b = x.T @ rng.standard_normal(x.shape)
    u, _, v = np.linalg.svd(b, full_matrices=False)
    q = u @ v
    logarithm = []
    a = torch.as_tensor(x, device=device, dtype=torch.float64)
    for _ in range(steps + 1):
        scores = a @ torch.as_tensor(q, device=device, dtype=a.dtype)
        goal = float(scores.pow(4).sum() / len(a))
        if logarithm and goal < logarithm[-1] - 1.0e-10:
            raise ArithmeticError("orthogonal update reduced concentration")
        logarithm.append(goal)
        if len(logarithm) > steps:
            break
        grad = (a.T @ scores.pow(3)).cpu().numpy()
        u, _, v = np.linalg.svd(grad, full_matrices=False)
        q = u @ v
    return q, np.asarray(logarithm)


@dataclass(frozen=True)
class Axes:
    whitening: np.ndarray
    rotate: np.ndarray
    floor: float

    @property
    def matrix(self):
        return self.whitening @ self.rotate

    def concentration(self, x):
        z = x @ self.whitening
        z = z / np.sqrt(self.floor**2 + np.sum(z * z, axis=1, keepdims=True))
        return float(np.mean(np.sum(z**4, axis=1))), float(
            np.mean(np.sum((z @ self.rotate) ** 4, axis=1))
        )


def orient(delta, *, regularization=0.05, device="cpu", steps=60):
    """Fit a change of basis using symmetric uncentered second moments."""
    x = np.asarray(delta, float)
    if (
        x.ndim != 2
        or len(x) < x.shape[1]
        or x.shape[1] < 2
        or not np.isfinite(x).all()
        or not 0 <= regularization <= 1
    ):
        raise ValueError("invalid perturbation sample")
    norm = np.linalg.norm(x, axis=1)
    limit = np.quantile(norm, 0.9)
    if limit < 1e-9:
        raise ValueError("insufficient nonzero changes")
    clipped = x * (limit / np.maximum(norm, limit))[:, None]
    vals, vecs = np.linalg.eigh(clipped.T @ clipped / len(x))
    mixed = (1 - regularization) * vals + regularization * vals.mean()
    if mixed.min() <= 1.0e-13 * mixed.max():
        raise ValueError("singular perturbation distribution")
    z = (vecs / np.sqrt(mixed)) @ vecs.T
    y = x @ z
    floor = float(0.3 * np.median(np.linalg.norm(y, axis=1)))
    if floor < 1.0e-10:
        raise ValueError("no typical change")
    y /= np.sqrt((y * y).sum(1, keepdims=True) + floor**2)
    r, history = fourth(y, device=device, steps=steps)
    return Axes(z, r, floor), history
