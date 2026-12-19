"""Read-only access to large, previously verified PFN embedding shards.

The training cache is an uncompressed sequence of NPZs. Share the two large
float16 matrices between local training runs and copy only the requested rows.
Keep all other arrays in their ordinary Store layout. This avoids holding
the archive, the individually decoded shards and a full concatenation at once.
"""

from dataclasses import dataclass
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from numpy.lib import format as binary

from .streams import Store, read_shards, stops


def mapped_rows(path, field):
    """Locate one stored NPY member. Accept only this cache's simple format."""
    with path.open("rb") as raw, ZipFile(raw) as archive:
        info = archive.getinfo(field + ".npy")
        if info.compress_type != ZIP_STORED or info.file_size != info.compress_size:
            raise ValueError("mapping needs an uncompressed array")
        # Opening the member consumes the ZIP local header. The ordinary
        # NumPy loader checks the CRC independently before this call.
        with archive.open(info, "r") as stream:
            offset = raw.tell()
            version = binary.read_magic(stream)
            if version != (1, 0):
                raise ValueError("unexpected embedding file version")
            shape, fortran, dtype = binary.read_array_header_1_0(stream)
            header = stream.tell()
        if (
            len(shape) != 2
            or shape[1] != 384
            or shape[0] < 0
            or fortran
            or dtype != np.float16
            or info.file_size != header + shape[0] * 384 * dtype.itemsize
        ):
            raise ValueError("wrong embedding array layout")
    if not shape[0]:
        return np.empty(shape, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", offset=offset + header, shape=shape)


@dataclass
class Blocks:
    """Take 1D row lists spanning shards. Preserve order and duplicates."""

    partitions: list
    ordered: list
    offsets: np.ndarray

    def __len__(self):
        return int(self.offsets[-1])

    @property
    def shape(self):
        return len(self), 384

    def __getitem__(self, indices):
        if isinstance(indices, slice):
            ix = np.arange(*indices.indices(len(self)))
        else:
            ix = np.asarray(indices)
        if (
            ix.ndim != 1
            or ix.dtype.kind not in "iu"
            or (ix < 0).any()
            or (ix >= len(self)).any()
        ):
            raise IndexError("invalid mapped row")
        out = np.empty((len(ix), 384), np.float16)
        if not len(ix):
            return out
        # Consecutive tokens from a patient are in a single file.
        group = np.searchsorted(self.offsets[1:], ix, side="right")
        starts = np.r_[0, np.flatnonzero(group[1:] != group[:-1]) + 1]
        for j, k in zip(starts, np.r_[starts[1:], len(ix)], strict=True):
            loc = group[j]
            where = self.ordered[loc][
                ix[j:k].astype(np.int64, copy=False) - self.offsets[loc]
            ]
            out[j:k] = self.partitions[loc][where]
        return out


def attach(path, store):
    """Retain exact logical order and check every mapped value."""
    with np.load(path, allow_pickle=False) as f:
        for key, source in (("anchors", "mentions"), ("chunks", "chunk_note")):
            matrix = mapped_rows(path, key)
            order = np.argsort(f[source], kind="stable")
            expected = getattr(store, key)
            if len(matrix) != len(order) or expected.shape != matrix.shape:
                raise ValueError("embedded rows disagree")
            for start in range(0, len(order), 8192):
                section = slice(start, start + 8192)
                if not np.array_equal(matrix[order[section]], expected[section]):
                    raise ValueError("mapped values differ from validated archive")
            setattr(store, key, Blocks([matrix], [order], np.array([0, len(order)])))
    return store


def panels(folder, expected, group, *, stride=1, block=64):
    for j, s in enumerate(
        read_shards(folder, expected, group, stride=stride, block=block)
    ):
        yield attach(folder / f"{j * stride * block:06d}.npz", s)


def stack(stores):
    """Join only the small indices and metadata."""
    if not stores:
        raise ValueError("empty embedding collection")

    def cat(key):
        return np.concatenate([getattr(s, key) for s in stores])

    def ptr(key):
        return stops(np.concatenate([np.diff(getattr(s, key)) for s in stores]))

    def mapped(key):
        chunks = [getattr(s, key) for s in stores]
        partitions = [arr for item in chunks for arr in item.partitions]
        order = [ix for item in chunks for ix in item.ordered]
        return Blocks(partitions, order, stops([len(x) for x in partitions]))

    rows = cat("rows")
    if len(np.unique(rows)) != len(rows):
        raise ValueError("duplicate patient")
    return Store(
        rows,
        cat("counts"),
        ptr("patient"),
        cat("days"),
        mapped("chunks"),
        ptr("chunk_ptr"),
        mapped("anchors"),
        cat("values"),
        cat("pos"),
        cat("keys"),
        ptr("mention_ptr"),
    )
