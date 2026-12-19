"""Reuse the PFN numeric detector on complete, summary-stripped notes."""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from oci.models.htr_number_summary import HTR_NUMBER_PATTERN
from oci.note_learning.reader import vocabulary
from oci.note_learning.records import Histories
from oci.representation_lab import windows

from .confirm_models import digest
from .raw_histories import split
from .reader_holdout import select


def source(path, group, codec, radius):
    return {
        "tokens": digest(path / "tokens.bin"),
        "records": digest(path / "records.npz"),
        "group": group,
        "tokenizer": codec,
        "radius": radius,
        "detector": HTR_NUMBER_PATTERN.pattern,
        "window": digest(Path(windows.__file__)),
    }


def read(file, expected, meta, size):
    with np.load(file, allow_pickle=False) as f:
        if str(f["source"]) != json.dumps(meta, sort_keys=True):
            raise ValueError("changed vocabulary or patient files")
        np.testing.assert_array_equal(f["rows"], expected)
        w = windows.Windows(f["words"], f["amount"], f["day"], f["patient"])
    w.validate(size)
    if len(w.patient) != len(expected) + 1 or w.words.shape[1] != 2 * meta["radius"]:
        raise ValueError("unexpected window dimensions")
    return w


def run(a):
    codec = vocabulary(a.data / "tokenizer.json")
    checksum = digest(a.data / "tokenizer.json")
    start = time.monotonic()
    for group in a.groups:
        groups = select(a.root) if group == "extra" else split(a.root, group)
        out = a.out / group
        out.mkdir(parents=True, exist_ok=True)
        for i, (key, rows) in enumerate(groups):
            if i % a.parts != a.part:
                continue
            path = (a.extra if group == "extra" else a.data / group) / key
            target = out / (key + ".npz")
            meta = source(path, group, checksum, a.radius)
            if not target.exists():
                data, people = Histories.load(path, checksum, group)
                order = np.argsort(people)
                np.testing.assert_array_equal(people[order], np.sort(rows))
                values = windows.recover(data, codec, radius=a.radius)
                result = values.subset(order[np.searchsorted(people[order], rows)])
                tmp = target.with_suffix(".writing")
                with tmp.open("xb") as f:
                    np.savez(
                        f,
                        rows=rows,
                        source=json.dumps(meta, sort_keys=True),
                        **{
                            k.name: getattr(result, k.name)
                            for k in dataclasses.fields(result)
                        },
                    )
                tmp.replace(target)
                del data, values, result
            w = read(target, rows, meta, codec.get_vocab_size())
            print(
                group,
                key,
                len(rows),
                len(w.amount),
                np.sum(np.diff(w.patient) == 0),
                round(time.monotonic() - start, 1),
                flush=True,
            )
            del w


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--extra", type=Path, default=Path("lab/reader_work/extra"))
    p.add_argument(
        "--groups",
        nargs="+",
        choices=("auxiliary", "develop", "indirect", "extra"),
        default=["auxiliary", "develop"],
    )
    p.add_argument("--radius", type=int, default=6)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--part", type=int, default=0)
    args = p.parse_args()
    if not 0 <= args.part < args.parts or args.radius < 1:
        p.error("unexpected selection or radius")
    run(args)
