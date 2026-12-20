"""Encode a different source cohort and a full destination cohort of synthetic histories.

Use only frozen historical models plus curves estimated on pretreatment information in
the context, with no access to the treatment simulations or evaluation measurements.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.directions import Projection
from oci.representation_lab import pairing, random_curves, streams
from oci.trajectory_learning.observations import Records

from . import match_read, pfn_read, transport_numbers, transport_records
from .confirm_models import digest
from .extra_panel import put
from .raw_histories import split


def readers(work, device):
    home = work / "whole/pfn"
    source = home / "best.pt"
    code = digest(source)
    reader, meta = pfn_read.checkpoint(source, device)
    report = json.loads((home / "projection/summary.json").read_text())
    p = home / "projection/axes.npz"
    fit = report["control"]
    tag = work / "matched/tagger.pt"
    net, detail = match_read.load(tag, device)
    if (
        reader.cfg.kind != "pfn"
        or meta["stride"] != 1
        or fit["model"] != code
        or fit["count"] != 80
        or fit["penalty"] != 0.15
        or fit["other"] == meta["trials"]
        or digest(p) != report["axes"]
        or detail["tagger"] != digest(Path(pairing.__file__))
        or not set(detail["sources"]) <= set(meta["records"])
        or any(z["words"] != meta["records"][k] for k, z in detail["sources"].items())
    ):
        raise ValueError("unmatched historical readers")
    return (
        reader,
        Projection.load(p, code),
        net,
        meta["records"],
        {"head": code, "directions": report["axes"], "tagger": digest(tag)},
    )


def arrays(path, rows):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"rows", "pfn", "text", "recorded"}:
            raise ValueError("unexpected inputs")
        np.testing.assert_array_equal(f["rows"], rows)
        out = {k: f[k] for k in ("pfn", "text", "recorded")}
    if not np.isfinite(out["pfn"]).all() or out["pfn"].shape != (len(rows), 80):
        raise ValueError("invalid numeric coordinates")
    for name in ("text", "recorded"):
        z = out[name]
        if (
            z.ndim != 2
            or z.shape[0] != len(rows)
            or np.isinf(z).any()
            or not 4 <= z.shape[1] <= 128
            or z.shape[1] % 4
        ):
            raise ValueError("invalid pre-index curve coordinates")
    return out


def checked(folder, i, site, home):
    file = folder / f"{i}.npz"
    meta = json.loads(file.with_suffix(".json").read_text())
    if (
        meta["version"] != "transport-curves-1"
        or meta["profile"] != site.profile()
        or digest(file) != meta["payload"]
    ):
        raise ValueError("different patients or measurements")
    for name, v in meta["original"].items():
        if digest(home / "data" / str(i) / name) != v:
            raise ValueError("different notes or measurements")
    return arrays(file, site.rows), meta


def encode(a, i, s, data, auxiliary):
    reader, proj, tagger, training, models = data
    cache, meta = transport_numbers.inputs(a, i, s.rows)
    transport_numbers.check_spec(meta, training, auxiliary, s.rows)
    site = a.home / "data" / str(i)
    ref = json.loads((site / "source.json").read_text())
    if ref["profile"] != s.profile() or any(
        digest(site / k) != v for k, v in ref["files"].items()
    ):
        raise ValueError("unmatched readings")
    info = {
        "version": "transport-curves-1",
        "profile": s.profile(),
        "input": meta,
        "models": models,
        "original": ref["files"],
        "threshold": 0.8,
        "code": {
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(pairing.__file__),
                Path(random_curves.__file__),
                Path(streams.__file__),
                Path(pfn_read.__file__),
                Path(transport_numbers.__file__),
            ]
        },
    }
    out = a.out / f"{i}.npz"
    marker = out.with_suffix(".json")
    if marker.is_file():
        _, doc = checked(a.out, i, s, a.home)
        if any(doc.get(k) != v for k, v in info.items()):
            raise ValueError("changed projection")
        return
    store = streams.Store.concatenate(
        list(streams.read_shards(cache, s.rows, "transport", block=64))
    )
    np.testing.assert_array_equal(store.rows, s.rows)
    hidden = pfn_read.extract(reader, store, s.rows, a.batch, a.device)
    numeric = proj.transform(hidden).astype(np.float32)
    tagged = pairing.predict(tagger, store, min_probability=info["threshold"])
    del store
    text, words = random_curves.features(tagged.records, s.n, tagged.score)
    series, channels = random_curves.features(
        Records.load(site / "numeric.npz", s.rows), s.n
    )
    part = out.with_suffix(".partial")
    with part.open("wb") as f:
        np.savez(f, rows=s.rows, pfn=numeric, text=text, recorded=series)
    arrays(part, s.rows)
    part.replace(out)
    put(
        marker,
        {
            **info,
            "text_count": len(words),
            "recorded_count": len(channels),
            "payload": digest(out),
        },
    )
    print(i, s.family, len(words), len(channels), text.shape, series.shape, flush=True)


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.23)
    a.out.mkdir(parents=True, exist_ok=True)
    data = readers(a.work, a.device)
    ids = split(a.root, "auxiliary")
    if set(data[3]) != {k for k, _ in ids}:
        raise ValueError("different training sample")
    auxiliary = np.concatenate([rows for _, rows in ids])
    groups = transport_records.populations(a.root)
    start = time.monotonic()
    for i in a.indices:
        encode(a, i, groups[i], data, auxiliary)
        print("elapsed", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=32)
    run(p.parse_args())
