"""Evaluation stress on development notes, under three changes to phrasing.

This constructs alternative inputs for the diagnostic. Match statements
actually present in the supplied notes. Absent mentions stay absent, even
when the synthetic patient table contains the unspoken answer. The only
way the supervised scoring table is used is after text feature extraction.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.phrases import Background, PhraseBasis, local_terms, presence

from .coverage import diagnostic, read_views, remove_summary
from .development_language import TEXT
from .discovery_inputs import selection
from .history import DEVELOP, cohorts

SELECTED = ("breast_q04", "lung_q02", "rectum_q03")


def catalogue(features):
    """Pair each controlled proposition with both polarities in five idioms."""
    refs = {}
    for j, f in enumerate(features):
        lines = [line.strip().split(" | ") for line in TEXT[f["name"]].strip().splitlines()]
        if len(lines) != 5 or any(len(line) != 2 for line in lines):
            raise ValueError("malformed alternatives")
        terms = f["definition"].removeprefix("1 = ").split(" 0 = ")
        if len(terms) != 2:
            raise ValueError("unexpected proposition")
        for col, term in enumerate(terms):
            choices = tuple(pair[col].strip() + "." for pair in lines)
            if term.lower() in refs or len(set(choices)) != 5:
                raise ValueError("duplicate form")
            refs[term.lower()] = (j, choices)
    return refs


def fragments(text, lookup):
    """Avoid a regex rewriting part of another proposition."""
    source = text.lower()
    if len(source) != len(text):
        source = "".join(c.lower() if len(c.lower()) == 1 else c for c in text)
    found = []
    for pattern, values in lookup.items():
        start = source.find(pattern)
        while start >= 0:
            found.append((start, -len(pattern), values))
            start = source.find(pattern, start + len(pattern))
    cursor = 0
    for pos, neg, info in sorted(found):
        if pos < cursor:
            continue
        yield text[cursor:pos]
        yield info
        cursor = pos - neg
    yield text[cursor:]


def alter(notes, rng, lookup, is_query, counts):
    """Perturb using the observed text alone. Never supply a truth vector."""
    names = ["varied", "new_site", "single", "omit"]
    items = {key: [] for key in names}
    seen = set()
    for note in remove_summary(notes):
        out = [[] for _ in names]
        for part in fragments(note["text"], lookup):
            if isinstance(part, str):
                for s in out:
                    s.append(part)
                continue
            j, phrases = part
            counts[0, j] += 1
            if j not in seen:
                counts[1, j] += 1
            x = int(rng.integers(5))
            site = int(rng.integers(3, 5) if is_query else rng.integers(0, 3))
            out[0].append(phrases[x])
            out[1].append(phrases[site])
            if j not in seen:
                out[2].append(phrases[x])
            seen.add(j)
        for key, parts in zip(names, out, strict=True):
            text = "".join(parts)
            if text.strip():
                items[key].append({"text": text, "day_from_index": note["day_from_index"]})
    yield from items.items()


def run(a):
    _, _, _, groups = cohorts(a.root)
    ref = Background.load(a.source / "base.npz")
    start = time.monotonic()
    for key in SELECTED[a.part :: a.parts]:
        i = DEVELOP.index(key)
        dst = a.out / key
        dst.mkdir(exist_ok=True, parents=True)
        if (dst / "diagnostic.json").exists():
            continue
        features = json.loads((a.design / key / "cohort.json").read_text())["disease_features"]
        lookup = catalogue(features)
        rows = selection(groups[key], i)
        query = set(rows[4096:])
        counts = np.zeros((2, len(features)), int)

        def styles(notes, j, lookup=lookup, query=query, counts=counts):
            return alter(notes, np.random.default_rng([495434, j]), lookup, j in query, counts)

        ids, _, text = read_views(a.root, a.corpus, i, styles)
        if not np.array_equal(ids, rows):
            raise ValueError("unexpected rows")
        result = {"counts": counts.tolist(), "n": len(rows)}
        print(
            key,
            np.round(counts.mean(1) / len(rows), 3),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        for name, records in text.items():
            keys, x, s, r = local_terms(records[:4096], ref, limit=3072)
            q = presence(keys, [z[0] for z in records[4096:]])
            np.savez_compressed(
                dst / (name + ".npz"),
                rows=rows,
                keys=keys,
                context=x.astype(bool),
                query=q.astype(bool),
                quality=s,
                multiple=r,
            )
            base = PhraseBasis.learn(
                keys[:1536], x[:, :1536], s[:1536], r[:1536], width=24, method="contrast"
            )
            z = base.project(np.vstack([x, q]), keys)
            target = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")[rows, 70:]
            stats = diagnostic(z, np.arange(4096), np.arange(4096, len(rows)), target)
            result[name] = {"r2": stats[0].tolist(), "coordinate": stats[1].tolist()}
            print(
                key,
                name,
                stats.shape[1],
                np.round(stats.mean(1), 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        (dst / "diagnostic.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--source", type=Path, default=Path("lab/local"))
    p.add_argument("--out", type=Path, default=Path("lab/language"))
    p.add_argument("--design", type=Path, default=Path("lab/text"))
    a = p.parse_args()
    if not 0 <= a.part < a.parts:
        p.error("invalid part")
    run(a)
