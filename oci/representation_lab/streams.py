"""Aligned ragged batches for the original PFN's chunk and numeric streams."""

import json
from dataclasses import dataclass

import numpy as np
import torch


def stops(lengths):
    return np.r_[0, np.cumsum(lengths, dtype=np.int64)]


def expand(ptr, indices):
    """Return ordered members of the requested segments, and their new owners."""
    start, count = ptr[indices], np.diff(ptr)[indices]
    owner = np.repeat(np.arange(len(indices)), count)
    member = np.arange(len(owner)) + (start - stops(count)[:-1])[owner]
    return member, owner


@dataclass
class Batch:
    lengths: np.ndarray
    days: np.ndarray
    chunks: torch.Tensor
    chunk_note: torch.Tensor
    anchors: torch.Tensor
    values: torch.Tensor
    mention_note: torch.Tensor


@dataclass
class Store:
    rows: np.ndarray
    counts: np.ndarray
    patient: np.ndarray
    days: np.ndarray
    chunks: np.ndarray
    chunk_ptr: np.ndarray
    anchors: np.ndarray
    values: np.ndarray
    pos: np.ndarray
    keys: np.ndarray
    mention_ptr: np.ndarray

    def validate(self):
        n = len(self.rows)
        if not n or len(np.unique(self.rows)) != n or self.rows.shape != (n,):
            raise ValueError("missing or duplicate histories")
        if (
            self.counts.shape != (n, 2)
            or np.any(self.counts < 0)
            or np.any(self.counts[:, 0] > self.counts[:, 1])
        ):
            raise ValueError("invalid chunk counts")
        d = len(self.days)
        for p, length, size in [
            (self.patient, n, d),
            (self.chunk_ptr, d, len(self.chunks)),
            (self.mention_ptr, d, len(self.values)),
        ]:
            if (
                p.shape != (length + 1,)
                or p[0] != 0
                or p[-1] != size
                or p.dtype.kind not in "iu"
                or np.any(p[1:] < p[:-1])
            ):
                raise ValueError("invalid pointers")
        if (
            self.days.shape != (d,)
            or np.any(np.diff(self.patient) < 1)
            or not np.isfinite(self.days).all()
            or np.any(self.days > 0)
        ):
            raise ValueError("expected pretreatment notes")
        dt = np.diff(self.days)
        dt[self.patient[1:-1] - 1] = 0
        if np.any(dt < 0):
            raise ValueError("unordered note days")
        if (
            not np.array_equal(np.diff(self.chunk_ptr[self.patient]), self.counts[:, 0])
            or self.chunks.shape != (len(self.chunks), 384)
            or self.anchors.shape != (len(self.values), 384)
        ):
            raise ValueError("unequal encoded measurements")
        if (
            not (
                self.pos.shape
                == self.values.shape
                == self.keys.shape
                == (len(self.values),)
            )
            or not np.isfinite(self.values).all()
            or not np.isfinite(self.pos).all()
            or np.any(np.abs(self.pos - 0.5) > 0.5)
        ):
            raise ValueError("invalid mention")
        for x in (self.anchors, self.chunks):
            for lo in range(0, len(x), 16384):
                block = x[lo : lo + 16384]
                if block.dtype == np.float16:
                    # All-ones exponent is reserved for infinities and NaNs.
                    invalid = ((block.view(np.uint16) & 0x7C00) == 0x7C00).any()
                else:
                    invalid = not np.isfinite(block).all()
                if invalid:
                    raise ValueError("invalid embedding")

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            rows, counts, days = f["rows"], f["counts"], f["days"]
            patient = stops(f["lengths"])
            idx, units = f["mentions"], f["chunk_note"]
            if (
                not len(rows)
                or (idx < 0).any()
                or (units < 0).any()
                or (idx >= len(days)).any()
                or (units >= len(days)).any()
            ):
                raise ValueError("unmatched note")
            # Number mentions are emitted round-robin across notes. The
            # attention reduction requires its CPU index sorted by note.
            pos = np.argsort(idx, kind="stable")
            order = np.argsort(units, kind="stable")
            out = cls(
                rows,
                counts,
                patient,
                days,
                f["chunks"][order],
                stops(np.bincount(units, minlength=len(days))),
                f["anchors"][pos],
                f["values"][pos],
                f["pos"][pos],
                f["keys"][pos],
                stops(np.bincount(idx, minlength=len(days))),
            )
        out.validate()
        return out

    @classmethod
    def concatenate(cls, stores):
        def cat(k):
            return np.concatenate([getattr(s, k) for s in stores])

        def ptr(k):
            return stops(np.concatenate([np.diff(getattr(s, k)) for s in stores]))

        if len(stores) == 1:
            return stores[0]
        if not stores:
            raise ValueError("empty store")
        out = cls(
            cat("rows"),
            cat("counts"),
            ptr("patient"),
            cat("days"),
            cat("chunks"),
            ptr("chunk_ptr"),
            cat("anchors"),
            cat("values"),
            cat("pos"),
            cat("keys"),
            ptr("mention_ptr"),
        )
        if len(np.unique(out.rows)) != len(out.rows):
            raise ValueError("duplicate patient")
        return out

    def batch(self, ix, device="cpu"):
        ix = np.asarray(ix)
        if (
            ix.ndim != 1
            or not len(ix)
            or ix.dtype.kind not in "iu"
            or ix.min() < 0
            or ix.max() >= len(self.rows)
        ):
            raise ValueError("invalid patient index")
        notes, _ = expand(self.patient, ix)
        chunks, owner = expand(self.chunk_ptr, notes)
        numbers, note = expand(self.mention_ptr, notes)

        def gather(array, indices):
            return torch.from_numpy(array[indices]).to(device)

        return Batch(
            np.diff(self.patient)[ix],
            self.days[notes],
            gather(self.chunks, chunks),
            torch.from_numpy(owner).to(device),
            gather(self.anchors, numbers),
            gather(self.values, numbers),
            torch.from_numpy(note),
        )

    def num_km(self, context, query, *, device="cpu", k=128, tau=0.70):
        """PFN NumKM, clustered and robustly scaled on context only."""
        from oci.longitudinal.note_numbers import project_cached_num_km

        indices = np.r_[context, query]
        if (
            indices.dtype.kind not in "iu"
            or indices.ndim != 1
            or len(context) < 2
            or len(query) < 1
            or len(indices) != len(np.unique(indices))
            or indices.min() < 0
            or indices.max() >= len(self.rows)
            or k < 1
            or not 0 <= tau <= 1
        ):
            raise ValueError("expected separate context and query patients")
        c, q = project_cached_num_km(
            self.anchors,
            self.values,
            self.pos,
            self.mention_ptr[self.patient],
            np.asarray(context),
            np.asarray(query),
            k,
            torch.device(device),
            tau=tau,
            mention_keys=self.keys,
        )
        return torch.cat([c, q]).cpu().numpy()


def read_shards(base, expected, group, *, stride=1, block=64):
    """Fail closed on incomplete shards, row order changes or mixed readers."""
    spec = None
    if stride < 1 or block < 1:
        raise ValueError("invalid block selection")
    for start in range(0, len(expected), stride * block):
        path = base / f"{start:06d}.npz"
        with np.load(path, allow_pickle=False) as f:
            v = json.loads(str(f["identity"]))
            if (
                v["block"] != block
                or v["group"] != group
                or (spec is not None and spec != v)
            ):
                raise ValueError("inconsistent note reader")
            spec = v
        s = Store.load(path)
        if not np.array_equal(s.rows, expected[start : start + block]):
            raise ValueError("patient order changed")
        yield s
