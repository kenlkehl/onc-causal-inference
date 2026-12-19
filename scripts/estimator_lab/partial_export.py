"""Export learned corrections to a frozen, intermittently observed text reader."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from oci.note_learning import inference
from oci.representation_lab import coarsening as model

from . import history_adapter, visibility, visit_archive
from .confirm_models import digest
from .history import DEVELOP

MODES = (*visibility.MODES, "short")
METHODS = ("identity", *model.ARCH)


def keep_mask(z, rows, mode):
    if (
        rows.shape != (z.n,)
        or rows.dtype.kind not in "iu"
        or len(set(rows)) != z.n
        or min(rows) < 0
    ):
        raise ValueError("missing or duplicate patient id")
    if mode == "full":
        return np.ones(len(z.dates), bool)
    if mode == "recent":
        return z.dates >= -90
    if mode == "lag":
        return z.dates < -14
    if mode not in ("fragment", "short"):
        raise ValueError("unknown coverage")
    # Generate the same pseudorandom samples regardless of batch/order.
    draws = np.concatenate(
        [
            np.random.default_rng(
                [1599773 if mode == "fragment" else 1497801, int(row)]
            ).random(n)
            for row, n in zip(rows, np.diff(z.patients), strict=True)
        ]
    )
    prop = 0.2 if mode == "fragment" else 1 / (1 + (z.lengths / 128.0) ** 1.5)
    return draws < prop


def run_adapter(z, mask, reference, models, device, batch):
    """Drop every unobserved feature and date before calling either network."""
    visible = z.select(mask)
    panel = model.Panel(visible, device)
    return model.encode(panel, reference, models, batch=batch), np.diff(
        visible.patients
    )


def lexical(mapping, docs, *, block=384):
    rows = np.flatnonzero(np.diff(docs.patient) > 0)
    out = np.full((docs.n, mapping.width), np.nan, np.float32)
    for start in range(0, len(rows), block):
        ix = rows[start : start + block]
        out[ix] = mapping.transform(docs.subset(ix))
    return out


def name(mode, k):
    return mode + "_" + k


def version(a, i):
    tag = DEVELOP[i] + ".npz"
    vis = SimpleNamespace(history=a.bundle, raw=a.notes, clean=a.clean)
    return {
        "sources": visibility.files(vis, i),
        "visible": digest(a.visible / tag),
        "visits": digest(a.cache / "develop" / tag),
        "weights": {k: digest(a.out / (k + ".pt")) for k in model.ARCH},
        "training": digest(a.out / "study.json"),
        "code": {
            p.name: digest(p)
            for p in [
                Path(m.__file__)
                for m in [history_adapter, visibility, visit_archive, inference, model]
            ]
            + [Path(__file__)]
        },
        "modes": list(MODES),
    }


def read(path, identity, rows):
    with np.load(path, allow_pickle=False) as d:
        if json.loads(str(d["identity"])) != identity:
            raise ValueError("different sources for chart reconstruction")
        np.testing.assert_array_equal(d["rows"], rows)
        counts = {k: d[name(k, "counts")] for k in MODES}
        matrices = {}
        for k in MODES:
            n = counts[k]
            if (
                n.shape != (len(rows),)
                or n.dtype.kind not in "iu"
                or n.min() < 0
                or (n > counts["full"]).any()
                or (k == "full" and n.min() == 0)
            ):
                raise ValueError("invalid observed visit counts")
            local = d[name(k, "local")]
            if local.shape != (len(rows), 64):
                raise ValueError("unexpected lexical features")
            parts = {}
            for m in METHODS:
                z = np.column_stack((d[name(k, m)], local))
                if (
                    z.shape != (len(rows), 144)
                    or not np.isfinite(z[n > 0]).all()
                    or not np.isnan(z[n == 0]).all()
                ):
                    raise ValueError("inconsistent partial history")
                parts[m] = z
            matrices[k] = parts
    return matrices, counts


def export(a, i, identity, rows, reader, reference, nets):
    pop = DEVELOP[i]
    tag = pop + ".npz"
    cache = a.cache / "develop" / tag
    visits = visit_archive.read(cache, visit_archive.version(a, "develop", pop), rows)
    docs = visit_archive.source(a, "develop", pop, rows)
    for x, y in (
        (docs.patient, visits.patients),
        (docs.dates, visits.dates),
        (np.diff(docs.ptr), visits.lengths),
    ):
        np.testing.assert_array_equal(x, y)
    original, sizes = visibility.read(a.visible / tag, identity["sources"], rows)
    frozen, ctx = reader.fit_context(docs.subset(np.arange(visibility.CONTEXT)))
    if frozen.local is None or frozen.local.width != 64:
        raise ValueError("expected complete local reader")
    np.testing.assert_allclose(
        ctx[:, 80:], original["full"][: visibility.CONTEXT, 80:], rtol=0.002, atol=0.002
    )
    data = {}
    for k in MODES:
        mask = keep_mask(visits, rows, k)
        y, count = run_adapter(visits, mask, reference, nets, a.device, a.batch)
        if k in original:
            np.testing.assert_array_equal(count, sizes[k])
            # Independent re-encoding using only retained notes must reproduce
            # the original measurement. Keep legacy values for direct comparisons.
            old = original[k]
            np.testing.assert_allclose(
                y["identity"], old[:, :80], rtol=0.002, atol=0.002, equal_nan=True
            )
            y["identity"] = old[:, :80]
            local = old[:, 80:]
        else:
            cropped = visibility.subset(docs, mask)
            np.testing.assert_array_equal(np.diff(cropped.patient), count)
            local = lexical(frozen.local, cropped)
        data.update({name(k, j): v for j, v in y.items()})
        data[name(k, "local")] = local
        data[name(k, "counts")] = count
    file = a.destination / tag
    tmp = file.with_suffix(".writing")
    with tmp.open("wb") as f:
        np.savez(f, rows=rows, identity=json.dumps(identity), **data)
    read(tmp, identity, rows)
    tmp.replace(file)


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.24)
    reference = history_adapter.source(a)
    nets, _ = history_adapter.restore(a)
    reader = inference.load(a.bundle, device=a.device).reader
    a.destination.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for i in a.indices:
        path = a.destination / (DEVELOP[i] + ".npz")
        with np.load(a.clean / path.name, allow_pickle=False) as f:
            rows = f["rows"]
        spec = version(a, i)
        if not path.exists():
            export(a, i, spec, rows, reader, reference, nets)
        values, counts = read(path, spec, rows)
        for k in MODES:
            delta = [
                round(
                    float(
                        np.nanmean(
                            (v[:, :80] - values["full"]["identity"][:, :80]) ** 2
                        )
                        ** 0.5
                    ),
                    5,
                )
                for v in values[k].values()
            ]
            print(
                i,
                k,
                round(counts[k].mean(), 2),
                int(np.sum(counts[k] == 0)),
                *delta,
                round(time.perf_counter() - start, 1),
                flush=True,
            )


def paths(p):
    history_adapter.paths(p)
    p.add_argument("destination", type=Path)
    p.add_argument("--visible", type=Path, default=Path("lab/reader_work/visible"))
    p.add_argument("--clean", type=Path, default=Path("lab/clean"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    paths(p)
    p.add_argument(
        "--indices",
        type=int,
        nargs="+",
        default=range(len(DEVELOP)),
        choices=range(len(DEVELOP)),
    )
    run(p.parse_args())
