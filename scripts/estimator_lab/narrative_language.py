"""Development only. Embedding-assisted transfer tests on full notes.

Collect the exact strings needed for query matching, with no latent
state or outcome. Fit the recurring vocabulary strictly on the context.
Control storage of the intermediate file like a copy of the records.
"""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.clauses import clauses
from oci.estimator_lab.language import SentenceEncoder
from oci.estimator_lab.phrase_groups import alternatives, indicators

from .report_inputs import N, histories
from .reports_local import observed


def extract(i, a):
    path = a.out / f"words_{i}.json.gz"
    if path.exists():
        raise FileExistsError(path)
    x, names = observed(i, a.raw)
    valid = alternatives(x[:N])
    names = names[valid].tolist()
    ids, notes = histories(i, a.root, a.corpus)
    with np.load(a.raw / f"input_{i}.npz") as f:
        np.testing.assert_array_equal(ids, f["rows"])
    rows = [[sorted(clauses([note])) for note in group] for group in notes[N:]]
    u = [set().union(*item) for item in rows]
    np.testing.assert_array_equal(indicators(u, names).toarray(), x[N:, valid])
    all_terms = set().union(*u)
    print(
        i,
        "available",
        len(all_terms),
        len(names),
        int(np.median([len(row) for row in u])),
        flush=True,
    )
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "xt", encoding="utf-8") as f:
        json.dump({"terms": names, "rows": rows}, f)
    tmp.replace(path)


def read(root, i):
    with gzip.open(root / f"words_{i}.json.gz", "rt", encoding="utf-8") as f:
        data = json.load(f)
    return data["terms"], data["rows"]


def vocab(terms, docs):
    rows = [set().union(*a) for a in docs]
    return terms + sorted(set().union(*rows).difference(terms))


def encode(i, root, encoder, mode, batch=8192):
    start = time.monotonic()
    names, docs = read(root, i)
    terms = vocab(names, docs)
    folder = root / mode / str(i)
    folder.mkdir(exist_ok=True, parents=True)
    # Save inner products with the learned vocabulary for memory efficiency.
    from oci.estimator_lab.phrase_groups import normalize

    known = encoder(names)
    center = known.mean(0)
    standard = normalize(known - center)
    from hashlib import sha256

    identifier = sha256(json.dumps(terms).encode() + known.tobytes()).hexdigest()
    meta = folder / "vectors.npz"
    if meta.exists():
        with np.load(meta) as f:
            if str(f["identifier"]) != identifier or f["batch"] != batch:
                raise ValueError("different language embeddings or input")
    else:
        with meta.open("xb") as f:
            np.savez(f, axes=known, identifier=identifier, batch=batch)
    for j in range(len(names), len(terms), batch):
        path = folder / f"group_{j}.npy"
        if path.exists():
            continue
        actual = encoder(terms[j : j + batch])
        sim = normalize(actual - center) @ standard.T
        if not np.isfinite(sim).all():
            raise ValueError("nonfinite similarity")
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, sim.astype(np.float32))
        tmp.replace(path)
        print(i, j + len(actual), len(terms), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--raw", type=Path, default=Path("lab/report_inventory"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--out", type=Path, default=Path("lab/narrative_language"))
    p.add_argument("--encoder", type=Path)
    p.add_argument("--mode", default="small")
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.encoder:
        lm = SentenceEncoder(a.encoder, device=a.device, batch_size=a.batch)
        for i in a.indices:
            encode(i, a.out, lm, a.mode)
    else:
        a.out.mkdir(exist_ok=True, parents=True)
        for i in a.indices:
            extract(i, a)
