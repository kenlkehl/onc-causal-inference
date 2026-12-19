"""Export all recorded numerical streams from unsealed synthetic histories.

This translates the Stream C record schema. It makes no clinical feature
selection and does not inspect trial roles or the simulated patient table.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from oci.trajectory_learning.observations import Records

from .confirm_models import digest
from .raw_histories import split

COLUMNS = ["patient_id", "labs", "pros", "vitals", "encounters"]


def flatten(data, owner):
    """Each result inherits the date and patient of the containing panel."""
    ids = pc.list_parent_indices(data).to_numpy()
    return pc.list_flatten(data), owner[ids], ids


def terms(table):
    for kind in COLUMNS[1:]:
        obs, patient, _ = flatten(table[kind].combine_chunks(), np.arange(len(table)))
        days = obs.field("day_from_index").to_numpy(zero_copy_only=False)
        if kind == "labs":
            f, r, s = flatten(obs.field("results"), patient)
            yield r, days[s], f.field("value"), ("lab", f.field("component"), f.field("unit"))
        if kind == "pros":
            f, r, s = flatten(obs.field("responses"), patient)
            yield (
                r,
                days[s],
                f.field("score"),
                (
                    "pro",
                    pc.take(obs.field("instrument"), s),
                    pc.take(obs.field("recall_days"), s).cast(pa.string()),
                    f.field("symptom"),
                    f.field("attribute"),
                ),
            )
        if kind == "vitals":
            for col in obs.type:
                if col.name not in ("delta_years", "day_from_index"):
                    yield patient, days, obs.field(col.name), ("vital", col.name)
        if kind == "encounters":
            yield patient, days, None, ("setting", obs.field("setting"))
            for code in ("icd10cm", "cpt"):
                names, r, s = flatten(obs.field(code), patient)
                yield r, days[s], None, (code, names)


def pack(chunks, keys, parts, positions):
    for ids, day, raw, fields in terms(chunks):
        if not len(ids):
            continue
        if raw is None:
            value = np.ones(len(ids), np.float32)
        else:
            value = raw.to_numpy(zero_copy_only=False).astype(np.float32)
        if all(isinstance(t, str) for t in fields):
            key = "|".join(fields)
            index = np.full(len(ids), keys.setdefault(key, len(keys)), dtype=np.int32)
        else:
            if any(
                pc.any(pc.match_substring(f, "|")).as_py() for f in fields if not isinstance(f, str)
            ):
                raise ValueError("channel values may not contain the separator")
            tokens = pc.binary_join_element_wise(*fields, "|")
            if tokens.null_count:
                raise ValueError("missing measurement identifier")
            data = tokens.dictionary_encode()
            mapping = np.array(
                [keys.setdefault(k, len(keys)) for k in data.dictionary.to_pylist()], dtype=np.int32
            )
            index = mapping[data.indices.to_numpy()]
        use = np.isfinite(value)
        parts.append((positions[ids[use]], index[use], day[use].astype(np.float32), value[use]))


def cohort(base, idx, rows):
    parts = []
    keys = {}
    names = {int(idx[i].split(":")[1]): j for j, i in enumerate(rows)}
    if len(names) != len(rows) or any(idx[r].split(":")[0] != base.name for r in rows):
        raise ValueError("inconsistent cohort records")
    for file in sorted((base / "records").glob("*.parquet")):
        pf = pq.ParquetFile(file)
        pid = pf.read(columns=["patient_id"], use_threads=False).column(0).to_numpy()
        which = [j for j, key in enumerate(pid) if int(key) in names]
        if which:
            pos = np.array([names.pop(int(pid[j])) for j in which], np.int32)
            table = pf.read(columns=COLUMNS[1:], use_threads=False).take(which)
            pack(table, keys, parts, pos)
    if names or not parts:
        raise ValueError("missing histories")
    fields = [np.concatenate(x) for x in zip(*parts, strict=True)]
    return Records(len(rows), tuple(keys), *fields)


def run(a):
    idx = json.loads((a.root / "train" / "patient_ids.json").read_text())
    if not 0 <= a.part < a.parts:
        raise ValueError("invalid part")
    start = time.monotonic()
    source = (
        digest(Path(__file__))
        + digest(a.root / "manifest.json")
        + digest(a.corpus / "manifest.json")
    )
    for group in a.groups:
        directory = a.out / group
        directory.mkdir(parents=True, exist_ok=True)
        for key, rows in split(a.root, group)[a.part :: a.parts]:
            dst = directory / (key + ".npz")
            if dst.exists():
                Records.load(dst, rows, source)
                continue
            stream = cohort(a.corpus / "cohorts" / key, idx, rows)
            stream.save(dst, rows, source)
            print(
                group,
                key,
                len(rows),
                len(stream.keys),
                len(stream.row),
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument(
        "--groups", nargs="+", choices=["auxiliary", "develop"], default=["auxiliary", "develop"]
    )
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    run(p.parse_args())
