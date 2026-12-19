"""Save anonymized sentence incidences for the new-wording experiment.

The optional raw strings stay in the local synthetic research directory
so the language model can be run once for each distinct text. No patient
identifier, response, treatment or manually chosen finding goes to it.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import save_npz

from oci.estimator_lab.clauses import clauses, compile_clauses, encode_units

from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .language_shift import SELECTED, alter, catalogue
from .text_inputs import read_records


def collect(a, key):
    start = time.monotonic()
    lookup = catalogue(json.loads((a.design / key / "cohort.json").read_text())["disease_features"])
    _, _, _, groups = cohorts(a.root)
    rows = selection(groups[key], DEVELOP.index(key))
    ids = json.loads((a.root / "train" / "patient_ids.json").read_text())
    out = a.out / key
    out.mkdir(parents=True, exist_ok=True)
    if (out / "sentences.json").exists():
        raise FileExistsError(out)
    views = {name: [None] * len(rows) for name in a.variants}
    index = {k: i for i, k in enumerate(rows)}
    counts = np.zeros((2, len(lookup) // 2), int)
    for k, notes in read_records(a.corpus, key, ids, rows):
        j = index[k]
        variants = alter(notes, np.random.default_rng([495434, k]), lookup, j >= 4096, counts)
        for name, panel in variants:
            if name in views:
                views[name][j] = clauses(panel)
    print(key, "collected", round(time.monotonic() - start, 1), flush=True)
    units = {}
    for name, records in views.items():
        with np.load(a.source / key / (name + ".npz"), allow_pickle=False) as f:
            if not np.array_equal(rows, f["rows"]):
                raise ValueError("misaligned records")
            text, x, d, quality = compile_clauses(
                records, 4096, f["keys"], f["quality"], size=a.size
            )
        ids = np.array([units.setdefault(v, len(units)) for v in text])
        np.savez_compressed(out / (name + ".npz"), rows=rows, width=d, quality=quality, index=ids)
        save_npz(out / (name + "_design.npz"), x)
        print(key, name, d, x.shape, round(time.monotonic() - start, 1), flush=True)
    (out / "sentences.json").write_text(json.dumps(list(units)) + "\n")


def embed(a):
    import torch

    torch.set_num_threads(1)
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.15)
    for key in a.groups:
        out = a.out / key
        start = time.monotonic()
        texts = json.loads((out / "sentences.json").read_text())
        if (out / "embeddings.npy").exists():
            raise FileExistsError(out)
        z = encode_units(texts, a.model, device=a.device, batch_size=a.batch)
        if not np.isfinite(z).all():
            raise ValueError("non-finite embeddings")
        np.save(out / "embeddings.npy", z)
        print(key, z.shape, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int, nargs="?")
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--source", type=Path, default=Path("lab/language"))
    p.add_argument("--out", type=Path, default=Path("lab/clauses"))
    p.add_argument("--design", type=Path, default=Path("lab/text"))
    p.add_argument("--size", type=int, default=2048)
    p.add_argument("--variants", nargs="+", default=["varied", "single", "new_site"])
    p.add_argument("--groups", nargs="+", choices=SELECTED, default=SELECTED)
    p.add_argument("--model", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=96)
    a = p.parse_args()
    if a.model:
        if a.part is not None:
            p.error("specify groups for embedding")
        embed(a)
    elif a.part is None or not 0 <= a.part < a.parts:
        p.error("invalid part")
    else:
        for key in a.groups[a.part :: a.parts]:
            collect(a, key)
