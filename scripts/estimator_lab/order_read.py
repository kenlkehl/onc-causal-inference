"""Probe which components of dated amounts the earlier PFN reader uses."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.directions import Projection
from oci.representation_lab import number_order, pairing, readers, streams

from . import match_read, pfn_read, reader_features
from .confirm_models import digest
from .pfn_numkm import align, exact_panel
from .raw_histories import split
from .reader_holdout import CONTEXT


def models(a):
    path = a.home / "pfn/best.pt"
    trained = digest(path)
    net, meta = pfn_read.checkpoint(path, a.device)
    if net.cfg.kind != "pfn":
        raise ValueError("expected explicit amount reader")
    directory = a.home / "width15/pfn"
    basis = directory / "basis.npz"
    cfg = json.loads((directory / "basis.json").read_text())
    if (
        cfg["fit"]["model"] != trained
        or cfg["digest"] != digest(basis)
        or cfg["fit"]["penalty"] != 0.15
        or cfg["diagnostic"]["directions"] != 80
    ):
        raise ValueError("unmatched projection")
    layer = Projection.load(basis, trained)
    tagger = a.home / "matched/tagger.pt"
    tags, key = match_read.load(tagger, a.device)
    sources = [
        next(iter(meta["records"].values())),
        next(iter(key["sources"].values()))["words"],
    ]
    inputs = {
        "reader": trained,
        "projector": digest(basis),
        "tagger": digest(tagger),
        "versions": {
            p.name: digest(p)
            for p in [
                Path(x.__file__) for x in [number_order, pairing, readers, streams]
            ]
            + [Path(__file__)]
        },
        "n": CONTEXT,
        "threshold": 0.8,
    }
    return net, tags, layer, sources, inputs


def export(a, key, rows, net, tags, proj, templates, inputs):
    old = a.home / "width15/pfn/values/develop" / (key + ".npz")
    with np.load(old, allow_pickle=False) as d:
        np.testing.assert_array_equal(rows, d["rows"])
        original = d["view_pfn"]
    store, info = exact_panel(a, key, rows)
    if any(
        info[k] != template[k]
        for k in ["encoder", "vocab", "codec", "code", "block"]
        for template in templates
    ):
        raise ValueError("different token or number extraction")
    in_study = np.zeros(len(rows), bool)
    in_study[align(store.rows, rows)[:CONTEXT]] = True
    recognized = pairing.predict(tags, store, min_probability=inputs["threshold"])
    variants, counts = number_order.interventions(store.values, recognized, in_study)

    def encode(s):
        return proj.transform(pfn_read.extract(net, s, rows, a.batch, a.device))

    predicted = encode(store)
    np.testing.assert_allclose(predicted, original, rtol=1.0e-4, atol=1.0e-4)
    values = {}
    for intervention, amounts in variants.items():
        out = encode(replace(store, values=amounts))
        if out.shape != original.shape or not np.isfinite(out).all():
            raise ValueError("inconsistent features")
        values["view_" + intervention] = out
    record = {**inputs, "source": info, "original": digest(old), "counts": counts}
    reader_features.save(a.destination / (key + ".npz"), record, rows, a.group, values)
    return counts


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.22)
    setup = models(a)
    groups = split(a.root, "develop")
    train = np.concatenate([r for _, r in split(a.root, "auxiliary")])
    for i in a.indices:
        key, rows = groups[i]
        if np.intersect1d(rows, train).size or len(rows) != 4608:
            raise ValueError("unexpected population")
        counts = export(a, key, rows, *setup)
        print(key, counts, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--indices", type=int, nargs="+", default=range(6), choices=range(6))
    p.add_argument("--home", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    p.set_defaults(group="develop", block=64)
    run(p.parse_args())
