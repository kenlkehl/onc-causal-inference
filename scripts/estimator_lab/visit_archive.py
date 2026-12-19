"""Build the per-note cache for studying incomplete pretreatment records."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning import full_text, inference
from oci.note_learning.records import Histories
from oci.representation_lab import each_visit

from . import raw_histories
from .confirm_models import digest
from .transport_features import SHA


def version(a, group, name):
    src = a.notes / group / name
    return {
        "source": group,
        "cohort": name,
        "reader": digest(a.bundle / "model.json"),
        "tokenizer": digest(a.bundle / "tokenizer.json"),
        "notes": digest(src / "records.npz"),
        "words": digest(src / "tokens.bin"),
        "code": {
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(full_text.__file__),
                Path(each_visit.__file__),
            )
        },
    }


def save(path, code, rows, visits):
    import json

    if visits.n != len(rows) or len(rows) != len(np.unique(rows)):
        raise ValueError("patient alignment failure")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".writing")
    with tmp.open("wb") as f:
        np.savez(
            f,
            rows=rows,
            version=json.dumps(code, sort_keys=True),
            features=visits.features,
            dates=visits.dates,
            lengths=visits.lengths,
            patients=visits.patients,
        )
    tmp.replace(path)
    path.with_suffix(".digest").write_text(digest(path))


def read(path, code, rows):
    import json

    if path.with_suffix(".digest").read_text() != digest(path):
        raise ValueError("changed note archive")
    with np.load(path, allow_pickle=False) as f:
        if json.loads(str(f["version"])) != code or not np.array_equal(f["rows"], rows):
            raise ValueError("different note records or study")
        data = each_visit.Visits(
            *(f[k] for k in ("features", "dates", "lengths", "patients"))
        )
    if data.n != len(rows) or len(rows) != len(np.unique(rows)):
        raise ValueError("incomplete histories")
    return data


def source(a, group, name, rows):
    h, ids = Histories.load(
        a.notes / group / name, digest(a.bundle / "tokenizer.json"), group
    )
    order = np.argsort(ids)
    np.testing.assert_array_equal(ids[order], np.sort(rows))
    indices = order[np.searchsorted(ids[order], rows)]
    np.testing.assert_array_equal(ids[indices], rows)
    return h.subset(indices)


def run(a):
    start = time.time()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.19)
    if digest(a.bundle / "model.json") != SHA["large"]:
        raise ValueError("unexpected text model")
    reader = inference.load(a.bundle, device=a.device).reader
    for g in a.groups:
        for name, rows in raw_histories.split(a.root, g):
            file = a.out / g / (name + ".npz")
            code = version(a, g, name)
            if not file.is_file():
                docs = source(a, g, name, rows)
                z = each_visit.encode(reader.sequence, docs, cache=True)
                save(file, code, rows, z)
                del docs, z
            result = read(file, code, rows)
            if (
                result.features.shape[1] != 2 * reader.sequence.config.dim
                or min(np.diff(result.patients)) == 0
            ):
                raise ValueError("unexpected source records")
            print(
                g,
                name,
                len(rows),
                len(result.dates),
                round(time.time() - start, 2),
                flush=True,
            )
            del result


def paths(parser):
    parser.add_argument(
        "--bundle", type=Path, default=Path("research_models/learned_history_large")
    )
    parser.add_argument("--notes", type=Path, default=Path("lab/raw_notes"))
    parser.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    parser.add_argument("--device", default="cuda")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    paths(p)
    p.add_argument("out", type=Path)
    p.add_argument("groups", nargs="+", choices=("auxiliary", "develop"))
    run(p.parse_args())
