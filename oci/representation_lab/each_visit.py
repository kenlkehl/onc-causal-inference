"""Frozen, within-note language features before any across-note pooling."""

from dataclasses import dataclass

import numpy as np
import torch

from oci.note_learning.full_text import SequenceStore, batches, segment_sum, statistics


@dataclass(frozen=True)
class Visits:
    features: np.ndarray
    dates: np.ndarray
    lengths: np.ndarray
    patients: np.ndarray

    def __post_init__(self):
        count = len(self.dates)
        if (
            self.features.ndim != 2
            or len(self.features) != count
            or not self.features.shape[1]
            or self.dates.shape != (count,)
            or self.lengths.shape != (count,)
            or self.lengths.dtype.kind not in "iu"
            or self.patients.ndim != 1
            or self.patients.dtype.kind not in "iu"
            or len(self.patients) < 2
            or self.patients[0] != 0
            or self.patients[-1] != count
            or np.any(np.diff(self.patients.astype(np.int64)) < 0)
            or np.any(self.lengths < 1)
            or not np.isfinite(self.features).all()
            or not np.isfinite(self.dates).all()
            or np.any(self.dates > 0)
        ):
            raise ValueError("incomplete note features or invalid dates")

    @property
    def n(self):
        return len(self.patients) - 1

    def select(self, keep):
        if keep.dtype != bool or keep.shape != self.dates.shape:
            raise ValueError("one indicator per note required")
        return Visits(
            self.features[keep],
            self.dates[keep],
            self.lengths[keep],
            np.r_[0, keep.cumsum()][self.patients],
        )


@torch.no_grad()
def encode(net, docs, *, patients=48, tiles=4096, cache=False):
    """The language encoder has no path from any other note to these outputs."""
    docs.validate()
    if net.training or min(tiles, patients) < 1:
        raise ValueError("need a frozen note reader and valid batch size")
    device = next(net.parameters()).device
    rows = np.flatnonzero(np.diff(docs.patient) > 0)
    x = np.empty((len(docs.dates), 2 * net.config.dim), dtype=np.float32)
    if len(rows):
        store = SequenceStore(docs, net.config.vocab, device=device, cache=cache)
        sizes = store.sizes(128)
        with torch.autocast(device.type, enabled=False):
            for ix in batches(rows, sizes, patients=patients, tiles=2 * tiles):
                batch = store.pack(ix)
                token = torch.cat([net.tiles(ids) for ids in batch.tokens.split(tiles)])
                sums = segment_sum(token, batch.segment, len(batch.days))
                start, end = docs.patient[ix[0]], docs.patient[ix[-1] + 1]
                if end - start != len(batch.days):
                    raise ValueError("unexpected note order")
                x[start:end] = net.window_norm(statistics(sums)).cpu().numpy()
    return Visits(x, docs.dates.copy(), np.diff(docs.ptr), docs.patient.copy())


def pooled(sequence, inputs, days, owner, n):
    """Finish the original patient reader on the supplied visits only."""
    scores, values = (
        sequence.notes(torch.cat([inputs, torch.log1p(-days[:, None])], 1))
        .float()
        .chunk(2, -1)
    )
    w = scores.clamp(-9.0, 9.0).exp()
    agg = segment_sum(torch.cat([w, w * values], 1), owner, n)
    return sequence.patient(statistics(agg))
