"""Additional unsealed synthetic cohorts for a cross-cohort comparison.

No clinical predictor table, study assignments, generated outcomes or
auxiliary responses are needed to choose these people or prepare records.
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from oci.note_learning.reader import vocabulary
from oci.note_learning.records import Histories, encode_histories
from oci.trajectory_learning.observations import Records

from . import series_inputs
from .confirm_models import digest
from .coverage import remove_summary
from .extra_histories import FRESH
from .history import CHECK, DEVELOP, cohorts
from .text_inputs import read_records


@dataclass(frozen=True)
class Split:
    family: str
    groups: tuple
    rows: np.ndarray
    n: int
    internal: int
    destination: str

    @property
    def q(self):
        return len(self.rows) - self.n - self.internal

    def profile(self):
        return {
            "family": self.family,
            "context": self.n,
            "internal": self.internal,
            "external": self.q,
            "source": [k for k, _ in self.groups if k != self.destination],
            "destination": self.destination,
        }


def partition(family, groups, seed, *, internal=192):
    """Reserve a whole cohort and an independent internal comparison sample."""
    if internal < 1 or len(groups) < 3 or any(len(v) < 1 for _, v in groups):
        raise ValueError("need several unsealed groups and a second query sample")
    names = [k for k, _ in groups]
    if len(set(names)) != len(groups):
        raise ValueError("duplicate cohorts")
    ordered = tuple(sorted(groups, key=lambda pair: pair[0]))
    key, external = min(ordered, key=lambda item: (len(item[1]), item[0]))
    source = np.concatenate([v for k, v in ordered if k != key])
    rng = np.random.default_rng([697521, seed])
    rows = np.r_[rng.permutation(source), rng.permutation(external)]
    if len(source) <= internal or len(np.unique(rows)) != len(rows):
        raise ValueError("overlapping patients or empty study")
    return Split(family, ordered, rows, len(source) - internal, internal, key)


def populations(root):
    m, index, used, other = cohorts(root)
    names = [x["cohort"] for x in m["cohorts"]]
    exclude = set(FRESH + CHECK + DEVELOP)
    selected = []
    for seed, name in enumerate(CHECK):
        family = m["cohorts"][names.index(name)]["cancer"]
        groups = [
            (c["cohort"], np.flatnonzero(index == j))
            for j, c in enumerate(m["cohorts"])
            if c["split"] == "train" and c["cancer"] == family and c["cohort"] not in exclude
        ]
        selected.append(partition(family, groups, seed))
    rows = np.concatenate([d.rows for d in selected])
    if (
        len(rows) != 18989
        or len(np.unique(rows)) != len(rows)
        or np.any(used[rows])
        or np.intersect1d(np.concatenate(list(other.values())), rows).size
        or sum(len(d.groups) for d in selected) != 22
    ):
        raise ValueError("patient population or split changed")
    return selected


def combine_numeric(parts, order):
    """Match arbitrary per-cohort key orders without changing values or dates."""
    keys = tuple(sorted(set().union(*(v.keys for v in parts))))
    ids = {k: i for i, k in enumerate(keys)}
    lengths = np.cumsum([0] + [v.n for v in parts])
    if not np.array_equal(np.sort(order), np.arange(lengths[-1])):
        raise ValueError("need a permutation of all records")
    inverse = np.argsort(order)
    r = np.concatenate(
        [inverse[v.row + start] for v, start in zip(parts, lengths[:-1], strict=True)]
    )
    c = np.concatenate(
        [np.asarray([ids[k] for k in v.keys], dtype=np.int32)[v.channel] for v in parts]
    )
    d = np.concatenate([v.day for v in parts])
    x = np.concatenate([v.value for v in parts])
    return Records(len(order), keys, r, c, d, x)


def load(path, split, sha):
    docs, idx = Histories.load(path, sha, "transport")
    np.testing.assert_array_equal(idx, split.rows)
    series = Records.load(path / "numeric.npz", split.rows)
    prefix = json.loads((path / "source.json").read_text())
    if prefix["profile"] != split.profile() or prefix["tokenizer"] != sha:
        raise ValueError("unequal inputs")
    for name in ("numeric.npz", "records.npz", "tokens.bin"):
        if digest(path / name) != prefix["files"][name]:
            raise ValueError("data changed")
    return docs, series


def run(a):
    start = time.monotonic()
    selected = populations(a.root)
    ids = json.loads((a.root / "train" / "patient_ids.json").read_text())
    t = vocabulary(a.tokenizer)
    sha = digest(a.tokenizer)
    base = a.corpus / "cohorts"
    source = digest(a.corpus / "manifest.json")
    for i in a.indices:
        split = selected[i]
        target = a.out / str(i)
        marker = target / "source.json"
        if marker.exists():
            if json.loads(marker.read_text())["corpus"] != source:
                raise ValueError("wrong corpus")
            load(target, split, sha)
            continue
        target.mkdir(exist_ok=True, parents=True)
        notes = {}
        patients = []
        parts = []
        for key, rows in split.groups:
            # Only dated pre-index records. No treatment or response fields.
            notes.update(
                (j, remove_summary(hist)) for j, hist in read_records(base, key, ids, rows)
            )
            print(i, key, "notes", len(rows), round(time.monotonic() - start, 1), flush=True)
            parts.append(series_inputs.cohort(base / key, ids, rows))
            patients.extend(rows)
            print(
                i,
                key,
                "numeric",
                len(parts[-1].row),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        order = {int(v): i for i, v in enumerate(patients)}
        numeric = combine_numeric(parts, np.array([order[v] for v in split.rows]))
        series = target / "numeric.npz"
        if series.exists():
            prior = Records.load(series, split.rows, source)
            if prior.keys != numeric.keys or not all(
                np.array_equal(getattr(numeric, f), getattr(prior, f))
                for f in ("row", "channel", "day", "value")
            ):
                raise ValueError("changed partial records")
        else:
            numeric.save(series, split.rows, source)
        docs = encode_histories([notes[k] for k in split.rows], t)
        if np.any(np.diff(docs.patient) == 0):
            raise ValueError("missing text")
        docs.tokens.astype("<u2").tofile(target / "tokens.bin")
        with (target / "records.npz").open("wb") as f:
            np.savez(
                f,
                patients=split.rows,
                sha=sha,
                split="transport",
                tokens=docs.ptr,
                notes=docs.patient,
                days=docs.dates,
            )
        info = {
            "tokenizer": sha,
            "profile": split.profile(),
            "corpus": source,
            "export": digest(Path(__file__)),
            "files": {
                key: digest(target / key) for key in ("records.npz", "tokens.bin", "numeric.npz")
            },
        }
        marker.write_text(json.dumps(info, sort_keys=True, indent=2) + "\n")
        load(target, split, sha)
        print(i, "verified", split.profile(), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("corpus", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--out", type=Path, default=Path("lab/transport/data"))
    p.add_argument(
        "--tokenizer", type=Path, default=Path("research_models/learned_history/tokenizer.json")
    )
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    run(p.parse_args())
