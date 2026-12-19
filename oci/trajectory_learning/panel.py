"""Training-only normalization of dated measurements and packed patient batches."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Scale:
    keys: tuple
    mean: tuple
    sd: tuple
    days: float

    @classmethod
    def fit(cls, records, include, *, min_people=32):
        """All normalization parameters use just the nominated training people."""
        if min_people < 2 or len(records) != len(include) or not records:
            raise ValueError("need several people in aligned records")
        totals = {}
        absolute = 0.0
        count = 0
        for obs, mask in zip(records, include, strict=True):
            if mask.shape != (obs.n,) or mask.dtype != bool:
                raise ValueError("need one training mask per population")
            keep = mask[obs.row]
            absolute += np.abs(obs.day[keep]).sum(dtype=np.float64)
            count += int(keep.sum())
            c = obs.channel[keep]
            w = obs.value[keep].astype(np.float64)
            distinct = np.unique(c.astype(np.int64) * obs.n + obs.row[keep]) // obs.n
            sizes = np.bincount(distinct, minlength=len(obs.keys))
            stats = np.stack(
                [np.bincount(c, weights=v, minlength=len(obs.keys)) for v in (None, w, w * w)]
                + [sizes],
                axis=1,
            )
            for key, s in zip(obs.keys, stats, strict=True):
                totals[key] = totals.get(key, 0) + s
        keys = tuple(sorted(k for k, v in totals.items() if v[3] >= min_people))
        if not keys:
            raise ValueError("no measurement seen often enough")
        n, s, q, _ = np.stack([totals[k] for k in keys]).T
        mean = s / n
        sd = np.sqrt(np.maximum(0, q / n - mean**2))
        return cls(
            keys,
            tuple(mean.tolist()),
            tuple(np.where(sd > 1.0e-7, sd, 1.0).tolist()),
            max(1.0, float(absolute / count)),
        )

    def __post_init__(self):
        if (
            not self.keys
            or len(self.keys) != len(self.mean)
            or len(self.keys) != len(self.sd)
            or len(set(self.keys)) != len(self.keys)
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.sd).all()
            or min(self.sd) <= 0
            or not np.isfinite(self.days)
            or self.days <= 0
        ):
            raise ValueError("invalid training normalization")

    def prepare(self, obs):
        lookup = {k: j for j, k in enumerate(self.keys)}
        ix = np.asarray([lookup.get(k, -1) for k in obs.keys], dtype=np.int32)[obs.channel]
        ok = ix >= 0
        row = obs.row[ok]
        key = ix[ok]
        raw = (obs.value[ok] - np.asarray(self.mean)[key]) / np.asarray(self.sd)[key]
        time = -obs.day[ok].astype(float)
        features = np.stack(
            [np.arcsinh(raw), np.arcsinh(time / self.days), np.log1p(time) / np.log1p(self.days)],
            axis=1,
        )
        if not np.isfinite(features).all():
            raise ValueError("nonfinite event")
        return row, key, features.astype(np.float32)


class Store:
    """Compressed ragged arrays without padding to the longest history."""

    def __init__(self, records, scale, device):
        self.device = torch.device(device)
        ptr = [0]
        keys = []
        channels = []
        for obs in records:
            row, k, x = scale.prepare(obs)
            order = np.argsort(row, kind="stable")
            keys.append(k[order])
            channels.append(x[order])
            lengths = np.bincount(row, minlength=obs.n)
            ptr.extend((ptr[-1] + lengths.cumsum()).tolist())
        self.ptr = np.asarray(ptr, dtype=np.int64)
        self.key = torch.as_tensor(np.concatenate(keys), device=self.device)
        self.x = torch.as_tensor(np.concatenate(channels), device=self.device)
        self.p = len(scale.keys)

    @property
    def n(self):
        return len(self.ptr) - 1

    def batch(self, index):
        ids = np.asarray(index)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or not len(ids)
            or ids.min() < 0
            or ids.max() >= self.n
        ):
            raise ValueError("invalid batch")
        left = self.ptr[ids]
        count = self.ptr[ids + 1] - left
        shifts = left - (np.cumsum(count) - count)
        owner = np.repeat(np.arange(len(ids), dtype=np.int64), count)
        starts = torch.as_tensor(shifts, device=self.device)
        row = torch.as_tensor(owner, device=self.device)
        take = starts.index_select(0, row) + torch.arange(len(owner), device=self.device)
        typ = self.key.index_select(0, take)
        return self.x.index_select(0, take), row * self.p + typ, len(ids)
