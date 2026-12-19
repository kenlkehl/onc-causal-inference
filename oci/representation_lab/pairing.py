"""Use agreement between measurements and charts as noisy supervision.

Only training uses both views of a chart. At inference the input to the
classifier is a frozen masked-position state. The numeric value and date are
then copied from the text and aggregated for that patient.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from oci.trajectory_learning.observations import Records

from .streams import Store


def candidate_channels(records, masks, min_people):
    """Opaque channel identifiers that have repeated, varying measurements."""
    if min_people <= 0:
        raise ValueError("positive minimum support required")
    stats = {}
    for obs, keep in zip(records, masks, strict=True):
        if keep.shape != (obs.n,) or keep.dtype != np.bool_:
            raise ValueError("incomplete patient selection")
        a = keep[obs.row]
        channel = obs.channel[a]
        pairs = np.unique(obs.row[a].astype("int64") * len(obs.keys) + channel)
        persons = np.bincount(pairs % len(obs.keys), minlength=len(obs.keys))
        low = np.full(len(obs.keys), np.inf)
        high = -low
        np.minimum.at(low, channel, obs.value[a])
        np.maximum.at(high, channel, obs.value[a])
        for j, name in enumerate(obs.keys):
            s, lo, hi = stats.get(name, (0, np.inf, -np.inf))
            stats[name] = s + persons[j], min(low[j], lo), max(high[j], hi)
    eligible = [
        (-s, key)
        for key, (s, low, high) in stats.items()
        if s >= min_people and high > low
    ]
    keys = tuple(sorted(k for _, k in sorted(eligible)[:62]))
    if not keys:
        raise ValueError("no sufficiently well measured channels")
    return keys


def mentions(store: Store):
    count = np.diff(store.mention_ptr)
    row = np.repeat(
        np.arange(len(store.rows)), np.diff(store.mention_ptr[store.patient])
    )
    day = np.repeat(store.days, count)
    return row, day, store.values


def match(store: Store, ref: Records, people, channels):
    """Candidate tags for each number. Exact equality at the stored precision.

    Index 0 is reserved for no coincident observation. Matching never selects
    one of several indistinguishable channels arbitrarily. Day indices are
    re-numbered to support both integer and fractional days.
    """
    if len(channels) > 62 or len(channels) != len(set(channels)) or not channels:
        raise ValueError("expected 1 to 62 unique channels")
    if len(people) != ref.n or len(np.unique(people)) != len(people):
        raise ValueError("invalid reference patients")
    indices = np.argsort(people)
    ix = np.searchsorted(people[indices], store.rows)
    if np.any(ix >= len(indices)) or not np.array_equal(
        people[indices[ix]], store.rows
    ):
        raise ValueError("patient not present")
    owners = np.full(len(people), -1, dtype=np.int64)
    owners[indices[ix]] = np.arange(len(store.rows))
    group = {key: i + 1 for i, key in enumerate(channels)}
    code = np.array([group.get(k, 0) for k in ref.keys], dtype=np.int64)[ref.channel]
    keep = (owners[ref.row] >= 0) & (code != 0)
    ids, t, x = mentions(store)
    if not keep.any() or len(ids) == 0:
        return np.ones(len(ids), np.int64)
    day, inv = np.unique(np.r_[t, ref.day[keep]], return_inverse=True)
    if len(day) * len(store.rows) >= (1 << 32):
        raise ValueError("reduce the batch size")

    def packed(row, d, v):
        pid = row * len(day) + d
        # Treat signed zeros as the same reading.
        number = np.where(v == 0.0, 0.0, v).astype(np.float32).view(np.uint32)
        return (pid.astype(np.uint64) << np.uint64(32)) | number.astype(np.uint64)

    first = packed(ids, inv[: len(t)], x)
    second = packed(owners[ref.row[keep]], inv[len(t) :], ref.value[keep])
    pool, which = np.unique(second, return_inverse=True)
    flags = np.zeros(len(pool), np.int64)
    np.bitwise_or.at(flags, which, 1 << code[keep])
    loc = np.minimum(np.searchsorted(pool, first), len(pool) - 1)
    return np.where(pool[loc] == first, flags[loc], 1)


class Tagger(nn.Module):
    """The model only sees the words that surround the masked number."""

    def __init__(self, channels, width=160):
        super().__init__()
        self.channels = tuple(channels)
        self.width = width
        if (
            not 1 <= len(self.channels) <= 62
            or len(set(channels)) != len(channels)
            or width < 1
        ):
            raise ValueError("invalid classification task")
        self.net = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, width),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(width, len(channels) + 1),
        )

    def forward(self, anchors):
        return self.net(anchors.float()).float()


def partial_loss(logits, mask):
    """Negative log probability of the compatible set of labels."""
    if logits.ndim != 2 or mask.shape != (len(logits),) or mask.dtype != torch.int64:
        raise ValueError("need a nonempty label set for each mention")
    bit = 1 << torch.arange(logits.shape[1], device=logits.device, dtype=torch.long)
    allowed = (mask[:, None] & bit[None]) != 0
    good = torch.logsumexp(logits.masked_fill(~allowed, -torch.inf), 1)
    return torch.logsumexp(logits, 1) - good


@dataclass
class Tagged:
    records: Records
    score: np.ndarray
    index: np.ndarray


@torch.no_grad()
def predict(net, store, *, min_probability=0.80, batch=16384):
    if not 0 < min_probability <= 1 or batch < 1:
        raise ValueError("invalid decision threshold or batch")
    net.eval()
    device = next(net.parameters()).device
    result = []
    for i in range(0, len(store.values), batch):
        anchor = torch.as_tensor(store.anchors[i : i + batch], device=device)
        p = net(anchor).softmax(1)
        result.append(torch.stack(p.max(1), dim=1).cpu().numpy())
    score, kind = np.vstack(result).T if result else np.empty((2, 0), np.float32)
    if not np.isfinite(score).all():
        raise ValueError("invalid probabilities")
    pick = np.flatnonzero((kind > 0) & (score >= min_probability))
    row, day, val = mentions(store)
    data = Records(
        len(store.rows),
        net.channels,
        row[pick].astype(np.int32),
        kind[pick].astype(np.int32) - 1,
        day[pick],
        val[pick],
    )
    return Tagged(data, score[pick], pick)


def summarize(tagged):
    """Per-channel level, recent change and number of distinct days.

    Each date contributes at most one vote. Fit a regularized least-squares
    slope against time in 90-day units. Discount older measurements by an
    exponential weighting with mean lifetime 180 days. Missing channels or
    changes with no repeat observations have no estimated value.
    """
    obs = tagged.records
    p = len(obs.keys)
    size = p * obs.n
    if (
        np.any((tagged.score < 0) | (tagged.score > 1))
        or not np.isfinite(tagged.score).all()
    ):
        raise ValueError("invalid measurement confidence")
    # Keep the strongest occurrence per channel per day.
    cell = obs.row.astype(np.int64) * p + obs.channel
    order = np.lexsort((-tagged.score, obs.day, cell))
    new = (np.diff(cell[order]) != 0) | (np.diff(obs.day[order]) != 0)
    j = order[np.r_[True, new]] if len(order) else order
    t = obs.day[j].astype(float) / 90
    value = obs.value[j].astype(float)
    key = cell[j]
    most = np.full(size, -np.inf)
    np.maximum.at(most, key, t)
    w = tagged.score[j] * np.exp((t - most[key]) / 2.0)

    def total(v):
        return np.bincount(key, weights=v, minlength=size).astype(float)

    count = np.bincount(key, minlength=size)
    scale = total(w)
    safe = np.where(count > 0, scale, 1.0)
    level = total(w * value) / safe
    time = t - total(w * t)[key] / safe[key]
    slope = total(w * time * (value - level[key])) / (total(w * time**2) + 0.15)
    level[count == 0] = np.nan
    slope[count < 2] = np.nan
    return tuple(x.reshape(obs.n, p) for x in (level, slope, np.log1p(count)))
