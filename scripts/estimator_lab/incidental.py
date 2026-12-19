"""Stress case for readers that rely on common sentence strings.

Vary reporting circumstances around an unchanged clinical observation.
The modifiers carry no information about patient, treatment or response.
No extractor receives this list. It is a controlled variation of form,
not fully natural writing.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.clauses import clauses
from oci.estimator_lab.language import SentenceEncoder

from .oblique import sentences

BEFORE = (
    "Per history",
    "At intake",
    "Update",
    "By report",
    "Discussed today",
    "From interview",
    "Patient update",
    "History reviewed",
    "On further discussion",
    "Current notes",
    "Latest account",
    "Additional detail",
)
AFTER = (
    "patient report",
    "clarified",
    "per phone call",
    "recent interview",
    "verbally confirmed",
    "reported today",
    "from the visit",
    "as recorded",
    "per discussion",
    "by telephone",
    "clinic notes",
    "as noted above",
)


def form(k, sentence):
    return f"{BEFORE[k // len(AFTER)]}, {sentence} ({AFTER[k % len(AFTER)]})".lower()


def variation(rows, seed):
    # Assign independently. The caller uses this only inside the generator.
    rng = np.random.default_rng([162702, seed])
    m = len(BEFORE) * len(AFTER)
    return [{form(int(rng.integers(m)), s) for s in sorted(row)} for row in rows]


def words():
    vocab = sorted(
        {form(k, s) for s in sentences().ravel() for k in range(len(BEFORE) * len(AFTER))}
    )
    for s in vocab:
        assert clauses([{"text": s + ".", "day_from_index": -48}]) == {s}
    return vocab


def run(a):
    start = time.monotonic()
    vocab = words()
    print(len(vocab), flush=True)
    model = SentenceEncoder(a.path, device=a.device, batch_size=a.batch)
    z = model(vocab)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("xb") as f:
        np.savez(f, text=vocab, values=z)
    print(z.shape, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=128)
    run(p.parse_args())
