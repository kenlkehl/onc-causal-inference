"""Recover dated numbers from the text alone for a paired-history experiment.

One invocation writes the *observed* notes view. The companion measurements
are not needed for extraction. Use only specified Stream C training cohorts.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import pairing, random_curves, streams
from oci.trajectory_learning.observations import Records

from . import match_read, path_inputs, raw_histories
from .confirm_models import digest
from .history import DEVELOP

HISTORY = {"esophagus_q01": 6, "myeloma_q05": 2, "pancreas_q03": 12}
SITES = (*HISTORY, *DEVELOP)
THRESHOLD = 0.8


def roster(root):
    study = {}
    for group in ("develop", "auxiliary"):
        for site, ids in raw_histories.split(root, group):
            if site in SITES:
                if site in study or (site in DEVELOP) != (group == "develop"):
                    raise ValueError("changed dataset membership")
                study[site] = (group, ids)
    if set(study) != set(SITES):
        raise ValueError("incomplete historical split")
    population = np.concatenate([x for _, x in study.values()])
    if len(population) != len(np.unique(population)):
        raise ValueError("study populations overlap")
    return study


def pack(tagged, rows, wanted):
    """Reorder exactly once, then use the best match per channel and day."""
    index = path_inputs.invert(rows, wanted)
    raw = tagged.records
    if raw.n != len(index):
        raise ValueError("unmatched counts")
    aligned = Records(
        raw.n,
        raw.keys,
        index[raw.row].astype(np.int32),
        raw.channel,
        raw.day,
        raw.value,
    )
    return random_curves.by_day(aligned, tagged.score)


def export(blocks, model, wanted):
    fields = []
    offset = 0
    for block in blocks:
        marked = pairing.predict(model, block, min_probability=THRESHOLD)
        rec = marked.records
        fields.append(
            (
                block.rows,
                rec.row + offset,
                rec.channel,
                rec.day,
                rec.value,
                marked.score,
            )
        )
        offset += rec.n
    rows, r, c, d, v, s = (np.concatenate(items) for items in zip(*fields, strict=True))
    data = Records(len(rows), model.channels, r, c, d, v)
    return pack(pairing.Tagged(data, s, np.arange(len(s))), rows, wanted)


def selected(ids, stride):
    if stride <= 0 or ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError("invalid extraction sample")
    return ids[np.arange(len(ids)) // 64 % stride == 0]


def open_predictions(folder, site, ids):
    if site not in SITES:
        raise ValueError("unknown cohort")
    path = folder / (site + ".npz")
    info = json.loads(path.with_suffix(".json").read_text())
    if (
        info["name"] != site
        or info["data"] != digest(path)
        or info["threshold"] != THRESHOLD
    ):
        raise ValueError("different measurement cache")
    if info["script"] != digest(Path(__file__)) or info["reader"] != digest(
        Path(pairing.__file__)
    ):
        raise ValueError("incompatible extraction code")
    return Records.load(path, selected(ids, HISTORY.get(site, 1)), info["model"])


def extract(a, model, definition, site, group, ids):
    stride = HISTORY.get(site, 1)
    raw = a.raw / group / site
    src = a.cache / group / site
    out = a.out / (site + ".npz")
    log = out.with_suffix(".json")
    with np.load(raw / "records.npz", allow_pickle=False) as f:
        people = f["patients"]
        if str(f["split"]) != group:
            raise ValueError("unexpected group")
    if site in HISTORY:
        np.testing.assert_array_equal(people, ids)
    with np.load(src / "000000.npz", allow_pickle=False) as f:
        code = json.loads(str(f["identity"]))
    fit = definition["sources"]
    if any(x in fit for x in SITES) or any(
        code[k] != item["words"][k]
        for item in fit.values()
        for k in ("encoder", "code", "codec", "vocab")
    ):
        raise ValueError("wrong tagger or overlapping training populations")
    if code["notes"] != digest(raw / "records.npz") or code["tokens"] != digest(
        raw / "tokens.bin"
    ):
        raise ValueError("different raw text from cached anchors")
    info = {
        "model": digest(a.tagger),
        "script": digest(Path(__file__)),
        "reader": digest(Path(pairing.__file__)),
        "merge": digest(Path(random_curves.__file__)),
        "text": code,
        "threshold": THRESHOLD,
        "stride": stride,
        "name": site,
    }
    if log.exists():
        old = json.loads(log.read_text())
        if any(old[k] != val for k, val in info.items()):
            raise ValueError("changed extraction")
        val = open_predictions(a.out, site, ids)
        return val.n, len(val.row)
    wanted = selected(ids, stride)
    blocks = streams.read_shards(src, people, group, stride=stride)
    rec = export(blocks, model, wanted)
    rec.save(out, wanted, info["model"])
    info.update(data=digest(out), patients=len(wanted), readings=len(rec.row))
    tmp = log.with_suffix(".part")
    tmp.write_text(json.dumps(info, sort_keys=True, indent=2))
    tmp.replace(log)
    return rec.n, len(rec.row)


def main(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.08)
    start = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    cohorts = roster(a.root)
    net, metadata = match_read.load(a.tagger, a.device)
    for i in a.indices:
        site = SITES[i]
        counts = extract(a, net, metadata, site, *cohorts[site])
        print(i, site, *counts, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(len(SITES)))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument(
        "--tagger", type=Path, default=Path("lab/reader_work/matched/tagger.pt")
    )
    main(p.parse_args())
