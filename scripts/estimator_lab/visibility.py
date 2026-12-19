"""Apply three outcome-independent visibility rules to pretreatment records.

No simulated treatment, label or clinical factor appears in this step.
The only study adaptation uses the complete study histories.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning import inference
from oci.note_learning.records import Histories

from .confirm_models import digest
from .history import DEVELOP
from .transport_features import SHA

CONTEXT = 4096
SCENARIOS = ("recent", "lag", "fragment")
MODES = ("full", *SCENARIOS)


def subset(docs, keep):
    """Select whole notes without changing their dates or any patient index."""
    if keep.shape != docs.dates.shape or keep.dtype != bool:
        raise ValueError("one flag per note")
    per_patient = np.diff(np.r_[0, keep.cumsum()][docs.patient])
    lengths = np.diff(docs.ptr)
    picked = np.repeat(keep, lengths)
    values = Histories(
        docs.tokens[picked],
        np.r_[0, lengths[keep].cumsum()],
        docs.dates[keep],
        np.r_[0, per_patient.cumsum()],
    )
    values.validate()
    return values


def visible(docs, condition, ids):
    docs.validate()
    if (
        np.shape(ids) != (docs.n,)
        or ids.dtype.kind not in "iu"
        or min(ids) < 0
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("unaligned history ids")
    if condition == "recent":
        mask = docs.dates >= -90.0
    elif condition == "lag":
        mask = docs.dates < -14.0
    elif condition == "fragment":
        mask = np.concatenate(
            [
                np.random.default_rng([1599773, int(row)]).random(n) < 0.2
                for row, n in zip(ids, np.diff(docs.patient), strict=True)
            ]
        )
    else:
        raise ValueError("unknown visibility rule")
    return subset(docs, mask)


def apply(frozen, docs, *, block=384):
    # A patient with no notes has no observed text coordinate in either branch.
    present = np.flatnonzero(np.diff(docs.patient) > 0)
    meta = frozen.diagnostics()
    width = meta["shared_columns"] + meta["local_columns"]
    out = np.full((docs.n, width), np.nan, dtype=np.float32)
    for i in range(0, len(present), block):
        rows = present[i : i + block]
        out[rows] = frozen.transform(docs.subset(rows))
    if not np.isfinite(out[present]).all():
        raise ValueError("incomplete note predictions")
    return out


def side(docs, ids, n):
    if not 0 < n < docs.n or len(ids) != docs.n:
        raise ValueError("expected context and distinct queries")
    return [(docs.subset(np.arange(i, j)), ids[i:j]) for i, j in ((0, n), (n, docs.n))]


def encode(reader, docs, ids, n):
    (ctx, keys), (query, test) = side(docs, ids, n)
    if np.intersect1d(keys, test).size:
        raise ValueError("duplicate patient")
    frozen, x = reader.fit_context(ctx)
    out = {"full": np.vstack([x, apply(frozen, query)]).astype(np.float32)}
    counts = {"full": np.diff(docs.patient)}
    for mode in SCENARIOS:
        values = []
        sizes = []
        for h, r in [(ctx, keys), (query, test)]:
            cropped = visible(h, mode, r)
            values.append(apply(frozen, cropped))
            sizes.append(np.diff(cropped.patient))
        out[mode] = np.vstack(values)
        counts[mode] = np.concatenate(sizes)
    return out, counts


def files(a, i):
    cohort = DEVELOP[i]
    path = a.raw / "develop" / cohort
    return {
        "cohort": cohort,
        "index": i,
        "notes": digest(path / "records.npz"),
        "tokens": digest(path / "tokens.bin"),
        "selection": digest(a.clean / (cohort + ".npz")),
        "reader": digest(a.history / "model.json"),
        "script": digest(Path(__file__)),
    }


def read(path, identity, expected):
    with np.load(path, allow_pickle=False) as f:
        if json.loads(str(f["identity"])) != identity:
            raise ValueError("changed histories")
        np.testing.assert_array_equal(f["rows"], expected)
        data = {k: f[k] for k in MODES}
        counts = {k: f[k + "_count"] for k in MODES}
    for k, v in data.items():
        c = counts[k]
        if (
            v.shape != (len(expected), 144)
            or c.shape != (len(expected),)
            or (c < 0).any()
            or (c > counts["full"]).any()
            or not np.isfinite(v[c > 0]).all()
            or not np.isnan(v[c == 0]).all()
        ):
            raise ValueError("history vectors or missing rows changed")
    if min(counts["full"]) < 1:
        raise ValueError("expected observed study histories")
    return data, counts


def build(a):
    torch.set_num_threads(1)
    if digest(a.history / "model.json") != SHA["large"]:
        raise ValueError("wrong model")
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.24)
    codec = digest(a.history / "tokenizer.json")
    reader = inference.load(a.history, device=a.device).reader
    a.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for i in a.indices:
        key = DEVELOP[i]
        path = a.out / (key + ".npz")
        info = files(a, i)
        with np.load(a.clean / (key + ".npz"), allow_pickle=False) as f:
            expected = f["rows"]
        if not path.exists():
            hist, rows = Histories.load(a.raw / "develop" / key, codec, "develop")
            order = np.argsort(rows)
            ix = order[np.searchsorted(rows[order], expected)]
            np.testing.assert_array_equal(rows[ix], expected)
            if len(expected) != 4608 or len(rows) != len(expected):
                raise ValueError("unexpected cohort")
            values, counts = encode(reader, hist.subset(ix), expected, CONTEXT)
            temp = path.with_suffix(".partial")
            with temp.open("wb") as f:
                np.savez(
                    f,
                    identity=json.dumps(info),
                    rows=expected,
                    **values,
                    **{m + "_count": c for m, c in counts.items()},
                )
            read(temp, info, expected)
            temp.replace(path)
        data, counts = read(path, info, expected)
        with np.load(a.historical / (key + ".npz"), allow_pickle=False) as f:
            np.testing.assert_array_equal(f["rows"], expected)
            delta = data["full"] - f["view_large"]
        print(
            i,
            key,
            [round(c.mean(), 2) for c in counts.values()],
            "missing",
            int(np.sum(counts["fragment"] == 0)),
            "rms",
            float(np.sqrt((delta**2).mean())),
            round(time.perf_counter() - start, 2),
            flush=True,
        )


def paths(p):
    p.add_argument(
        "--history", type=Path, default=Path("research_models/learned_history_large")
    )
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--clean", type=Path, default=Path("lab/clean"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    paths(p)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument(
        "--historical", type=Path, default=Path("lab/reader_work/recorded/develop")
    )
    p.add_argument("--device", default="cuda")
    build(p.parse_args())
