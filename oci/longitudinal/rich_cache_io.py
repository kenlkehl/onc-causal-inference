"""Bounded-memory output and optional cohort checkpoints for the Stream C encoder."""
from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from inspect import signature
import hashlib
import io
import json
import os
import tempfile
from functools import wraps
from pathlib import Path

import numpy as np


BACKBONE_FILES = (
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    "vocab.txt", "vocab.json", "tokenizer.model", "sentencepiece.bpe.model", "spiece.model",
    "merges.txt", "special_tokens_map.json", "added_tokens.json",
)


def file_sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def backbone_sha256(path):
    """Bind both fast and slow tokenizer inputs to the encoder identity."""
    digest = hashlib.sha256()
    for name in BACKBONE_FILES:
        file = Path(path) / name
        if file.is_file():
            digest.update(name.encode() + b"\0" + file_sha256(file).encode() + b"\0")
    return digest.hexdigest()


def monitor_ids(value):
    """An empty CLI option leaves the monitor split to the hash rule."""
    return [c.strip() for c in value.split(",") if c.strip()] or None


def exclusive_build(fn):
    """Lock the output (second parameter) before either fresh or resumed writes."""
    params = signature(fn)
    output = list(params.parameters)[1]

    @wraps(fn)
    def run(*args, **kwargs):
        import fcntl
        out = Path(params.bind(*args, **kwargs).arguments[output]).resolve()
        if not out.name:
            raise ValueError("Use a dedicated cache or vocabulary output path")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.with_name("." + out.name + ".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fn(*args, **kwargs)
    return run


@contextmanager
def atomic_output(path):
    """Publish a complete file from a unique temporary path on the same filesystem."""
    with tempfile.NamedTemporaryFile(prefix="." + path.name + ".", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def split_checksums(directory):
    files = [p for p in directory.iterdir()
             if p.is_file() and p.name != "_completed.json" and not p.name.startswith(".")]
    return {p.name: {"size": p.stat().st_size, "sha256": file_sha256(p)} for p in files}


def verify_completed_split(directory, done):
    files = done.get("files", {})
    if not files:
        raise ValueError(f"Missing checksums for completed split {directory.name}")
    for name, record in files.items():
        path = directory / name
        if (path.name != name or not path.is_file() or path.is_symlink() or
                path.stat().st_size != record["size"] or file_sha256(path) != record["sha256"]):
            raise ValueError(f"Damaged completed split {directory.name}: missing or changed {name}. "
                             "Move the affected split directory aside before resuming.")


def verify_shards(corpus, qid, manifest, kind):
    """Only inspect the observed inputs read by the encoder."""
    prefix = f"cohorts/{qid}/{kind}/"
    files = {k: digest for k, digest in manifest["files"].items()
             if k.startswith(prefix + "part-") and k.endswith(".parquet")}
    parts = sorted((corpus / prefix).glob("part-*.parquet"))
    if not parts or set(files) != {p.relative_to(corpus).as_posix() for p in parts}:
        raise ValueError(f"Missing or extra {kind} shards in {qid}")
    for path in parts:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != files[path.relative_to(corpus).as_posix()]:
                raise ValueError(f"Wrong digest for {kind}/{path.name} in {qid}")
    return parts


def atomic_json(path, data):
    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class ArrayWriter:
    """Append rows directly behind a reserved NPY header. Publish only the final length.

    Each writer has at most one pending background write and one accumulating
    buffer. Checkpoints flush all buffers before recording the row counts.
    """

    def __init__(self, path, dtype, width=None, *, executor=None, restored_rows=None):
        self.path = path
        self.tmp = path.with_name("_" + path.name + ".part")
        self.dtype = np.dtype(dtype)
        self.width = width
        self.rows = 0 if restored_rows is None else int(restored_rows)
        self._pool = executor
        self._buffer = bytearray()
        self._pending = None
        self._start = len(self._header(0))
        self._stride = (width or 1) * self.dtype.itemsize
        # A crash can leave a subset of the files finalized after the last checkpoint.
        if restored_rows is not None and path.exists() and not self.tmp.exists():
            path.replace(self.tmp)
        if self.rows and self.tmp.exists():
            offset = self._start + self.rows * self._stride
            if self.tmp.stat().st_size < offset:
                raise ValueError(f"Truncated cache array {path.name}")
            self._fh = self.tmp.open("r+b")
            self._fh.seek(offset)
            self._fh.truncate()
        elif self.rows:
            raise FileNotFoundError(f"Missing cache array {path.name}")
        else:
            self._fh = self.tmp.open("wb")
            self._fh.write(self._header(0))

    def close(self):
        self._fh.close()

    def _header(self, n):
        header = io.BytesIO()
        shape = (n,) if self.width is None else (n, self.width)
        np.lib.format.write_array_header_2_0(
            header, dict(descr=self.dtype.str, fortran_order=False, shape=shape)
        )
        return header.getvalue()

    def _finish_pending(self):
        if self._pending is not None:
            self._pending.result()
            self._pending = None

    def append(self, arr):
        a = np.ascontiguousarray(np.asarray(arr, dtype=self.dtype))
        a = a.reshape(-1) if self.width is None else a.reshape(-1, self.width)
        if not len(a):
            return
        self.rows += len(a)
        if self._pool is None:
            self._fh.write(a.tobytes())
            return
        self._buffer.extend(memoryview(a).cast("B"))
        if len(self._buffer) >= 8 << 20:
            self._finish_pending()
            self._pending = self._pool.submit(self._fh.write, self._buffer)
            self._buffer = bytearray()

    def flush(self):
        self._finish_pending()
        if self._buffer:
            self._fh.write(self._buffer)
            self._buffer.clear()
        self._fh.flush()
        if self._fh.tell() != self._start + self._stride * self.rows:
            raise IOError(f"Short write to {self.path.name}")

    def finalize(self):
        self.flush()
        header = self._header(self.rows)
        if len(header) != self._start:
            raise ValueError("Cannot update NPY header without shifting data")
        self._fh.seek(0)
        self._fh.write(header)
        self._fh.close()
        if self.tmp.stat().st_size != self._start + self._stride * self.rows:
            raise IOError(f"Incomplete array {self.path.name}")
        self.tmp.replace(self.path)


class CohortJournal:
    """Persist offsets and small feature tables for completed cohorts in order."""

    def __init__(self, directory, members):
        self.root = directory / "_progress"
        self.root.mkdir(exist_ok=True)
        self._writers = []
        self.rows = {}
        self.done = 0
        self.members = members
        for i, member in enumerate(members):
            part = self._path(i)
            if not part.is_file():
                break
            with np.load(part, allow_pickle=False) as chunk:
                if str(chunk["qid"]) != member["cohort"]:
                    raise ValueError(f"Cache cohort mismatch in {part}")
                self.rows = json.loads(str(chunk["rows"]))
            self.done += 1
        # A gap invalidates all later offsets. Otherwise another interruption
        # immediately after filling that gap would accept an obsolete tail.
        for part in self.root.glob("cohort-*.npz"):
            index = part.stem.removeprefix("cohort-")
            if index.isdecimal() and int(index) >= self.done:
                part.unlink()

    def __enter__(self):
        self.executor = ThreadPoolExecutor(3)
        return self

    def __exit__(self, *exc):
        self.executor.shutdown(wait=True)
        for w in self._writers:
            w.close()

    def writer(self, path, dtype, width=None):
        rows = int(self.rows[path.name]) if self.done else 0
        writer = ArrayWriter(path, dtype, width, executor=self.executor, restored_rows=rows)
        self._writers.append(writer)
        return writer

    def _path(self, i):
        return self.root / f"cohort-{i:04d}.npz"

    def restore(self, records, lists, documented):
        for i in range(self.done):
            with np.load(self._path(i), allow_pickle=False) as chunk:
                records.append(json.loads(str(chunk["record"])))
                for key, data in lists.items():
                    values = chunk[key]
                    if isinstance(data, array):
                        data.frombytes(np.asarray(values, dtype=data.typecode).tobytes())
                    elif values.ndim > 1:
                        # Keep row views into contiguous NumPy chunks. Expanding
                        # every float in the two feature matrices costs gigabytes.
                        data.extend(values)
                    else:
                        data.extend(values.tolist())
                documented.append(chunk["documented"])

    def checkpoint(self, writers, record, lists, starts, doc):
        for writer in writers.values():
            writer.flush()
            os.fsync(writer._fh.fileno())
        rows = {w.path.name: w.rows for w in writers.values()}
        part = self._path(self.done)
        tmp = part.with_suffix(".pending")
        with tmp.open("wb") as f:
            np.savez(f, qid=record["cohort"], record=json.dumps(record), rows=json.dumps(rows),
                     documented=doc, **{k: np.asarray(v[starts[k]:]) for k, v in lists.items()})
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(part)
        self.done += 1
