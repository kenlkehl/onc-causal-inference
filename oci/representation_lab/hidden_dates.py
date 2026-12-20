"""Pretrain a chart reader by predicting amounts on other pre-index days.

A single type is an anonymous cluster of numerical mentions. A date is
removed with all its prose and amounts. Neither channel labels nor observed
clinical endpoints are inputs to the reader.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import readers, streams

SLOTS = 64
PRESENT = 0.20


def members(ptr, ix):
    """Order preserving expansion without scanning every patient in the store."""
    start = ptr[ix]
    length = ptr[ix + 1] - start
    parent = np.repeat(np.arange(len(start)), length)
    return np.arange(len(parent)) + (start - streams.stops(length)[:-1])[parent], parent


@dataclass(frozen=True)
class Dates:
    # Two pointer arrays from patient to distinct days and from day to note.
    person: np.ndarray
    note: np.ndarray
    clock: np.ndarray

    @classmethod
    def identify(cls, source):
        p = source.patient
        days = source.days
        if (
            p[0] != 0
            or p[-1] != len(days)
            or len(p) < 2
            or np.any(np.diff(p) <= 0)
            or not np.isfinite(days).all()
            or np.any(days > 0)
        ):
            raise ValueError("invalid pretreatment dates")
        delta = np.diff(days)
        delta[p[1:-1] - 1] = 0.0
        if (delta < 0).any():
            raise ValueError("unordered dates")
        # Each patient starts a fresh day, even when the adjacent days
        # for two different people coincide.
        begin = np.r_[True, delta > 0]
        begin[p[:-1]] = True
        boundary = np.r_[np.flatnonzero(begin), len(days)]
        return cls(np.searchsorted(boundary, p), boundary, days[boundary[:-1]])

    def split(self, ix, rng, *, rate=0.3):
        """Hold out at least one day but leave at least one per person."""
        if (
            not 0 < rate < 1
            or len(ix) == 0
            or len(ix) != len(np.unique(ix))
            or ix.min() < 0
            or ix.max() + 1 >= len(self.person)
        ):
            raise ValueError("invalid day sample")
        day, row = members(self.person, ix)
        length = np.bincount(row, minlength=len(ix))
        if (length < 2).any():
            raise ValueError("need at least two pre-index dates per person")
        r = rng.random(len(day))
        begin = streams.stops(length)[:-1]
        mask = r < rate
        mask |= r == np.minimum.reduceat(r, begin)[row]
        mask &= r != np.maximum.reduceat(r, begin)[row]
        # Handle tied random draws in case a low-precision source is used.
        mask[begin[np.add.reduceat(mask.astype(int), begin) == 0]] = True
        return (day[~mask], row[~mask]), (day[mask], row[mask])

    def pack(self, source, visible, device):
        """Materialize only visible chunks, mentions, values and time gaps."""
        day, row = visible
        notes, place = members(self.note, day)
        patient = row[place]
        n = np.bincount(patient)
        if n.min() < 1 or np.any(np.diff(patient) < 0):
            raise ValueError("missing or unsorted pretraining input")
        chunks, which = members(source.chunk_ptr, notes)
        mention, where = members(source.mention_ptr, notes)

        def take(a, idx):
            return torch.from_numpy(a[idx]).to(device)

        return streams.Batch(
            n,
            source.days[notes],
            take(source.chunks, chunks),
            torch.from_numpy(which).to(device),
            take(source.anchors, mention),
            take(source.values, mention),
            torch.from_numpy(where),
        )


@dataclass(frozen=True)
class Scale:
    keys: np.ndarray
    quantiles: np.ndarray

    @staticmethod
    def day_ids(store, dates):
        count = np.diff(store.mention_ptr[dates.note])
        return np.repeat(np.arange(len(count)), count)

    @classmethod
    def learn(cls, store, dates, dictionary, train, *, slots=SLOTS, bins=256):
        if (
            dictionary.shape != store.values.shape
            or dictionary.dtype.kind not in "iu"
            or dictionary.min() < 0
            or dictionary.max() >= 1024
            or bins < 4
            or slots < 1
            or len(train) == 0
            or train.min() < 0
            or train.max() >= len(store.rows)
            or len(np.unique(train)) != len(train)
        ):
            raise ValueError("invalid day labels")
        size = int(dictionary.max()) + 1
        days = cls.day_ids(store, dates)
        row = np.repeat(np.arange(len(store.rows)), np.diff(dates.person))
        hit = np.zeros(len(store.rows), bool)
        hit[train] = True
        ids = np.flatnonzero(hit[row[days]])
        ch = dictionary[ids]
        # Count people with at least two distinct days per channel.
        pairs = np.unique(days[ids] * size + ch)
        count = np.bincount(
            row[pairs // size] * size + pairs % size, minlength=len(store.rows) * size
        ).reshape(-1, size)
        order = np.argsort(-(count >= 2).sum(0), kind="stable")
        thresholds = (np.arange(bins) + 0.5) / bins
        keys = []
        rules = []
        for k in order:
            if (count[:, k] >= 2).sum() == 0:
                break
            values = store.values[ids[ch == k]]
            grid = np.quantile(values, thresholds, method="inverted_cdf")
            if grid[0] == grid[-1]:
                continue
            keys.append(k)
            rules.append(grid)
            if len(keys) == slots:
                break
        if len(keys) != slots:
            raise ValueError("not enough repeated channels")
        return cls(np.asarray(keys), np.vstack(rules))

    def targets(self, store, dates, dictionary):
        """Average empirical percentile scores within person, date and type."""
        if (
            dictionary.shape != store.values.shape
            or not np.isfinite(store.values).all()
        ):
            raise ValueError("misaligned amounts")
        length = len(dates.clock)
        out = np.zeros((length, len(self.keys)), np.float32)
        count = np.zeros_like(out)
        days = self.day_ids(store, dates)
        for j, (k, g) in enumerate(zip(self.keys, self.quantiles, strict=True)):
            ix = np.flatnonzero(dictionary == k)
            x = store.values[ix]
            rank = (
                np.searchsorted(g, x, side="left") + np.searchsorted(g, x, side="right")
            ) / len(g) - 1.0
            weight = np.sqrt(3.0) * rank
            out[:, j] = np.bincount(days[ix], weights=weight, minlength=length)
            count[:, j] = np.bincount(days[ix], minlength=length)
        out /= np.maximum(count, 1.0)
        out[count == 0] = np.nan
        return out


def time_coordinate(days):
    """Prior dates only, in [-1,1] with zero at day -120."""
    if np.any(days > 0) or not np.isfinite(days).all():
        raise ValueError("need pretreatment date")
    return 2.0 * np.exp2(np.asarray(days, dtype=np.float32) / 120.0) - 1.0


def holdout(output, row, days, labels):
    """Two losses, each averaged over patients with an applicable target.

    The clock enters only here. Neither the date nor the labels are inputs
    to the history encoder. The incidence objective predicts the fraction
    of dates of that person on which the channel is recorded.
    """
    if (
        output.ndim != 3
        or output.shape[1] != 3
        or labels.ndim != 2
        or output.shape[2] != labels.shape[1]
        or len(row) != len(labels)
        or row.shape != (len(days),)
    ):
        raise ValueError("misaligned date batch")
    n = len(output)
    good = torch.isfinite(labels)
    mean, trend, freq = output[row].unbind(1)
    z = mean + days[:, None] * trend
    dev = (z - labels.nan_to_num()).square() * good
    occ = F.binary_cross_entropy_with_logits(freq, good.float(), reduction="none")

    def by_person(x):
        return x.new_zeros(n).index_add(0, row, x.sum(-1))

    amount = by_person(dev)
    exposure = by_person(good.float())
    per = by_person(occ) / by_person(torch.ones_like(occ)).clamp_min(1.0)
    has = exposure > 0
    # Numerators and denominators allow exact aggregation across batches.
    return torch.stack(
        (
            (amount / exposure.clamp_min(1.0)).sum(),
            has.float().sum(),
            per.sum(),
            per.new_tensor(float(n)),
        )
    )


def loss(totals):
    return totals[0] / totals[1].clamp_min(1.0) + PRESENT * totals[2] / totals[
        3
    ].clamp_min(1.0)


class DateReader(nn.Module):
    """Predict hidden-day means, time trends and recording frequency."""

    def __init__(self, kind, slots=SLOTS):
        super().__init__()
        if kind not in ("pfn", "masked") or slots < 1:
            raise ValueError("unsupported hidden-date reader")
        self.kind = kind
        self.reader = readers.PFNReader(readers.Config(kind))
        self.out = nn.Linear(self.reader.cfg.width, slots * 3)
        self.slots = slots
        with torch.no_grad():
            self.out.bias[2 * slots :].fill_(-2.0)

    def predictions(self, x):
        return self.out(x).float().reshape(-1, 3, self.slots)

    def forward(self, batch):
        return self.predictions(self.reader(batch))


def separate(dates, values, ix, *, penalty=2.0):
    """A separate ridge trend fit for each patient and anonymous channel."""
    if values.ndim != 2 or len(values) != len(dates.clock) or penalty <= 0:
        raise ValueError("incorrect reference information")
    rows = []
    for j in ix:
        t, u = dates.person[j : j + 2]
        y = values[t:u]
        x = time_coordinate(dates.clock[t:u])[:, None]
        good = np.isfinite(y).astype(np.float64)
        y = np.nan_to_num(y).astype(float)
        a = good.sum(0) + penalty
        b = (good * x).sum(0)
        c = (good * x * x).sum(0) + penalty
        v = y.sum(0)
        z = (x * y).sum(0)
        det = a * c - b * b
        rows.append(np.stack(((c * v - b * z) / det, (a * z - b * v) / det)))
    return np.stack(rows)
