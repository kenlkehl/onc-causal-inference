"""Apply frozen readers to each version of the development histories.

Regenerate all inputs after modifying a note. In particular, a neural
feature may not be computed on the original wording if a different
representation in the same prediction received rewritten text.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.lexical import LexicalEncoder
from oci.estimator_lab.opposition import Opposition
from oci.estimator_lab.orient import Orientation

from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .language_shift import SELECTED, alter, catalogue
from .text_inputs import read_records


def build(a):
    start = time.monotonic()
    _, _, _, groups = cohorts(a.root)
    ids = json.loads((a.root / "train" / "patient_ids.json").read_text())
    encoders = {}
    for entry in a.encoders:
        name, orientation = entry.split(":")
        encoders[name] = (
            LexicalEncoder.load(a.features / (name + ".pt")),
            Orientation.load(a.features / (orientation + ".npz")),
        )
    base = next(iter(encoders.values()))[0].vocab
    for m, _ in encoders.values():
        if not (
            np.array_equal(m.vocab.words, base.words)
            and np.array_equal(m.vocab.anchors, base.anchors)
            and m.vocab.recent == base.recent
        ):
            raise ValueError("different vocabularies")
    n = 4096
    for key in SELECTED[a.part :: a.parts]:
        out = a.out / key
        out.mkdir(exist_ok=True, parents=True)
        if any(out.glob("*.npz")):
            raise FileExistsError(out)
        i = DEVELOP.index(key)
        rows = selection(groups[key], i)
        lookup = catalogue(
            json.loads((a.design / key / "cohort.json").read_text())["disease_features"]
        )
        counter = np.zeros((2, len(lookup) // 2), int)
        pos = {k: j for j, k in enumerate(rows)}
        storage = {}
        for k, notes in read_records(a.corpus, key, ids, rows):
            j = pos[k]
            for name, group in alter(
                notes, np.random.default_rng([495434, k]), lookup, j >= n, counter
            ):
                if name not in storage:
                    storage[name] = np.empty((len(rows), base.dimension), np.float16)
                storage[name][j] = base.transform(group)[0]
        for name, t in storage.items():
            # NaN means the numeric phrase was absent. The fitted model handles it.
            if np.isinf(t).any():
                raise ValueError("invalid features")
            result = {}
            for tag, (model, op) in encoders.items():
                z = np.vstack(
                    [
                        model.forward_batch(torch.from_numpy(t[j : j + 128])).numpy()
                        for j in range(0, len(t), 128)
                    ]
                )
                result[tag] = op.apply(z).astype(np.float32)
            with np.load(a.source / key / (name + ".npz"), allow_pickle=False) as d:
                if not np.array_equal(rows, d["rows"]):
                    raise ValueError("misalignment")
                keys = d["keys"][:1536]
                x = d["context"][:, :1536].astype(np.float32)
                local = Opposition.learn(
                    keys, x, d["quality"][:1536], d["multiple"][:1536], width=24
                )
                result["local"] = local.project(np.vstack([x, d["query"][:, :1536]]), keys)
            if not all(np.isfinite(v).all() for v in result.values()):
                raise ValueError("nonfinite representation")
            np.savez_compressed(out / (name + ".npz"), rows=rows, **result)
            print(key, name, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--design", type=Path, default=Path("lab/text"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--features", type=Path, default=Path("lab/history"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--source", type=Path, default=Path("lab/language"))
    p.add_argument("--out", type=Path, default=Path("lab/rewritten"))
    p.add_argument(
        "--encoders",
        nargs="+",
        default=["denoise64:denoise64_words_logcosh", "raw64:raw64_tasks_fourth"],
    )
    a = p.parse_args()
    if not 0 <= a.part < a.parts:
        p.error("invalid part")
    build(a)
