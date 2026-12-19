"""Check patient independence and exact text reuse in the unsealed training corpus.

Only the row inventory and *pre-index* token arrays are read. Results are
aggregate counts. Never export document digests or patient identifiers.
"""

import argparse
import csv
import itertools
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import (
    chart_check,
    extra_histories,
    history,
    raw_histories,
    reader_holdout,
    transport_records,
)
from .confirm_models import digest

LONG = 64


def groups(home, root):
    raw = home / "raw_notes"
    for split in ("auxiliary", "develop"):
        for name, idx in raw_histories.split(root, split):
            yield split, split, raw / split / name, idx
    for i in range(len(history.CHECK)):
        name, idx = chart_check.records(root, i)
        yield "checked", "text", home / "check_tokens/text" / name, idx
    for name, idx in extra_histories.locate(root):
        yield "additional", "extra", home / "extra" / name, idx
    for j, part in enumerate(transport_records.populations(root)):
        yield "transfer", "transport", home / "transport/data" / str(j), part.rows
    for name, idx in reader_holdout.select(root):
        yield "reserved", "extra", home / "reader_work/extra" / name, idx


def inventory(ids, work):
    if len(ids) != len(set(ids)):
        raise ValueError("repeated patient identifier")
    seen = set()
    for tag, split, path, rows in work:
        if (
            rows.ndim != 1
            or not len(rows)
            or rows.dtype.kind not in "iu"
            or rows.min() < 0
            or rows.max() >= len(ids)
            or len(set(rows)) != len(rows)
            or seen.intersection(rows)
        ):
            raise ValueError("unknown or overlapping cohort member")
        seen.update(rows)
    return len(seen)


def histories(path, expected, codec, split):
    with np.load(path / "records.npz", allow_pickle=False) as f:
        if str(f["sha"]) != codec or str(f["split"]) != split:
            raise ValueError("tokenizer or population mismatch")
        np.testing.assert_array_equal(np.sort(expected), np.sort(f["patients"]))
        days, person, token = (f[k] for k in ("days", "notes", "tokens"))
    if (
        len(person) != len(expected) + 1
        or person[0] != 0
        or person[-1] != len(days)
        or not np.isfinite(days).all()
        or (days > 0).any()
        or len(days) + 1 != len(token)
        or token[0] != 0
        or (np.diff(person) <= 0).any()
        or (np.diff(token) <= 0).any()
        or int(token[-1]) * 2 != (path / "tokens.bin").stat().st_size
    ):
        raise ValueError(
            "bad chronology, missing histories or mismatched token offsets"
        )
    contents = memoryview(np.memmap(path / "tokens.bin", dtype="u1", mode="r"))
    for left, right in itertools.pairwise(person):
        q = token[left : right + 1]
        # Use lexical contents without dates, person, site or note boundaries.
        full = sha256(contents[2 * q[0] : 2 * q[-1]]).digest()
        long_notes = [
            sha256(contents[2 * j : 2 * k]).digest()
            for j, k in itertools.pairwise(q)
            if k - j >= LONG
        ]
        yield full, long_notes, days[left:right]


def compare(work, codec):
    trained = set()
    complete_history = set()
    data = {}
    for tag, split, path, idx in work:
        if tag != "auxiliary" and not trained:
            raise ValueError("historical records must be checked first")
        totals = data.setdefault(tag, Counter())
        for key, notes, days in histories(path, idx, codec, split):
            matched = 0
            if tag == "auxiliary":
                trained.update(notes)
            else:
                matched = sum(v in trained for v in notes)
            repeated = key in complete_history
            complete_history.add(key)
            totals.update(
                records=1,
                notes=len(days),
                on_index=int(np.sum(days == 0)),
                repeated_history=int(repeated),
                long_notes=len(notes),
                same_as_train=matched,
                patients_with_match=int(matched > 0),
                all_long_matched=int(matched > 0 and matched == len(notes)),
            )
        print(tag, path.name, totals["records"], flush=True)
    return [{"group": k, **v} for k, v in data.items()]


def run(a):
    root = a.home / "rich_arrays"
    ids = json.loads((root / "train/patient_ids.json").read_text())
    work = list(groups(a.home, root))
    size = inventory(ids, work)
    tokenizer = digest(a.home / "raw_notes/tokenizer.json")
    report = compare(work, tokenizer)
    if sum(r["records"] for r in report) != size:
        raise ValueError("incomplete roster")
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "counts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    print("used", size, "available", len(ids), "tokenizer", tokenizer)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--home", type=Path, default=Path("lab"))
    run(p.parse_args())
