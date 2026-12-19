"""Verified, read-only sharing of numeric PFN history archives."""

import json
from dataclasses import fields

import numpy as np
import pytest
import torch

from oci.representation_lab import mapped
from oci.representation_lab.streams import Store, read_shards


def shard(path, lo, count=4, *, mentions=True):
    rng = np.random.default_rng(lo)
    lengths = rng.integers(1, 5, size=count)
    days = np.concatenate([np.arange(-k, 0) for k in lengths])
    notes = np.arange(len(days))
    units = rng.permutation(np.repeat(notes, 2))
    idx = rng.permutation(notes[::2]) if mentions else notes[:0]
    np.savez(
        path,
        identity=json.dumps({"block": 4, "group": "auxiliary"}),
        rows=np.arange(lo, lo + count),
        lengths=lengths,
        counts=np.column_stack([2 * lengths, 2 * lengths]),
        days=days,
        mentions=idx,
        chunk_note=units,
        chunks=rng.standard_normal((len(units), 384)).astype(np.float16),
        anchors=rng.standard_normal((len(idx), 384)).astype(np.float16),
        values=rng.standard_normal(len(idx)).astype(np.float32),
        pos=rng.random(len(idx)).astype(np.float32),
        keys=np.arange(len(idx), dtype=np.uint64),
    )


@pytest.mark.parametrize("stride", [1, 2])
def test_mapped_batch_order_stride_and_values(tmp_path, stride):
    for offset in (0, 4, 8, 12, 16):
        shard(
            tmp_path / f"{offset:06d}.npz",
            offset,
            min(4, 18 - offset),
            mentions=offset != 8,
        )
    args = tmp_path, np.arange(18), "auxiliary"
    lazy = list(mapped.panels(*args, stride=stride, block=4))
    full = Store.concatenate(list(read_shards(*args, stride=stride, block=4)))
    x = mapped.stack(lazy)
    x.validate()
    for key in fields(x):
        np.testing.assert_array_equal(getattr(x, key.name)[:], getattr(full, key.name))
    idx = np.array([len(x.rows) - 1, 1, 4, 6, 0, 1], dtype=np.uint32)
    obs, expected = x.batch(idx), full.batch(idx)
    for key in fields(obs):
        a, b = getattr(obs, key.name), getattr(expected, key.name)
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b)
        else:
            np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="duplicate"):
        mapped.stack([lazy[0], lazy[0]])
    assert not x.chunks.partitions[0].flags.writeable
    assert np.array_equal(x.chunks[::-2], full.chunks[::-2])
    assert x.chunks[:0].shape == (0, 384)
    for bad in [np.array(-1), [0, -1], [len(x.chunks)], [0.0], [True, False]]:
        with pytest.raises(IndexError):
            x.chunks[bad]


def test_archive_disagreement(tmp_path):
    file = tmp_path / "000000.npz"
    shard(file, 0)
    decoded = Store.load(file)
    decoded.chunks[0, 1] += 10
    with pytest.raises(ValueError, match="differ"):
        mapped.attach(file, decoded)
    with pytest.raises(ValueError, match="empty"):
        mapped.stack([])
    with pytest.raises(ValueError, match="patient order"):
        list(mapped.panels(tmp_path, np.arange(4)[::-1], "auxiliary", block=4))


def test_layout_contract(tmp_path):
    file = tmp_path / "panel.npz"
    x = np.zeros((3, 384), np.float16)
    np.savez_compressed(file, chunks=x)
    with pytest.raises(ValueError, match="uncompressed"):
        mapped.mapped_rows(file, "chunks")
    for data in (x.T.copy(), x.astype(np.float32), np.asfortranarray(x), x[0]):
        np.savez(file, chunks=data)
        with pytest.raises(ValueError, match="layout"):
            mapped.mapped_rows(file, "chunks")
