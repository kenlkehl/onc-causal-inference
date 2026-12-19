"""Orientation with one historical record per person and few trial responses.

No outcome from the comparison populations is consumed. A previous encoder
is held fixed throughout. The budget applies only to fitting the new map.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from oci.learned_axes import limited
from oci.note_learning.records import Histories

from .confirm_models import digest
from .event_train import trials


def allocation(group, reference, width, seed=4102893):
    """Random nested trial assignments balanced within population and split."""
    if (
        width < 1
        or group.ndim != 1
        or group.shape != reference.shape
        or reference.dtype != bool
        or not (reference.any() and (~reference).any())
    ):
        raise ValueError("need two sets of historical subjects")
    rng = np.random.default_rng(seed)
    ranks = np.empty((len(group), width), dtype=np.int32)
    for side in (reference, ~reference):
        for key in np.unique(group):
            ids = rng.permutation(np.flatnonzero((group == key) & side))
            for j in range(0, len(ids), width):
                ix = ids[j : j + width]
                # Each complete block has one occurrence of each task in each column.
                ranks[ix] = (rng.permutation(width)[None, :] + np.arange(len(ix))[:, None]) % width
    return ranks


def words(root, rows):
    """Use all tokenizer ids. No word list, concept extraction or type labels."""
    td = digest(root / "tokenizer.json")
    lookup = {int(k): i for i, k in enumerate(rows)}
    if len(lookup) != len(rows):
        raise ValueError("duplicate patients")
    values = []
    indices = []
    indptr = [0]
    perm = []
    for path in sorted((root / "auxiliary").glob("*/records.npz")):
        with np.load(path, allow_pickle=False) as f:
            if not any(int(i) in lookup for i in f["patients"]):
                continue
        history, ids = Histories.load(path.parent, td, "auxiliary")
        ptr = history.ptr[history.patient]
        for j, k in enumerate(ids):
            if int(k) not in lookup:
                continue
            token = history.tokens[ptr[j] : ptr[j + 1]]
            if not len(token):
                raise ValueError("an auxiliary patient has no text")
            v, c = np.unique(token, return_counts=True)
            indices.append(v)
            values.append(np.sqrt(c.astype(np.float32) / len(token)))
            indptr.append(indptr[-1] + len(v))
            perm.append(lookup[int(k)])
    if not np.array_equal(np.sort(perm), np.arange(len(rows))):
        raise ValueError("historical patients are incomplete or repeated")
    u = sparse.csr_matrix((np.concatenate(values), np.concatenate(indices), indptr))
    return u[np.argsort(perm)]


def fit(a):
    start = time.monotonic()
    manifest = a.data / "manifest.json"
    cfg = json.loads(manifest.read_text())
    patients = a.data / "cohorts.npz"
    if digest(patients) != cfg["patients"]:
        raise ValueError("different patients")
    with np.load(patients) as f:
        source, holdout, group, ref = f["aux"], f["query"], f["site"], f["reference"]
        people = f["people"]
    if (
        len(np.unique(source)) != len(source)
        or len(np.unique(holdout)) != len(holdout)
        or np.intersect1d(source, holdout).size
    ):
        raise ValueError("patient overlap")
    out = a.out / a.view
    if out.exists():
        raise ValueError("use a fresh output location")
    x = a.data / (a.view + ".npz")
    if digest(x) != cfg["files"][a.view]:
        raise ValueError("unrecognized embedding")
    with np.load(x) as f:
        design = limited.History.prepare(f["source"][~ref], group[~ref])
    out.mkdir(exist_ok=False, parents=True)
    stats = {
        "input": digest(manifest),
        "view": a.view,
        "fit": digest(Path(__file__)),
        "method": digest(Path(limited.__file__)),
        "weights": {},
    }

    def save(label, projection, detail):
        file = out / (label + "_map.npz")
        projection.save(file, digest(x))
        with np.load(x) as f:
            data = projection.transform(f["target"])
        dest = out / (label + ".npy")
        np.save(dest, data)
        stats["weights"][label] = {"mapping": digest(file), "projected": digest(dest), **detail}
        print(label, detail, round(time.monotonic() - start, 1), flush=True)

    # Finish and export the anchor-only run before opening any historical outcomes.
    stats["tokenizer"] = digest(a.text / "tokenizer.json")
    u = words(a.text, source[~ref])
    print("extra", u.shape, u.nnz, round(time.monotonic() - start, 1), flush=True)
    save("pieces", *design.from_anchors(u))
    del u
    t = digest(a.trials)
    if t in (cfg["prior"], cfg["directions"]):
        raise ValueError("must fit the projection with other historical trials")
    stats["trials"] = t
    ass, y = trials(a.trials, people, source)
    n = 64
    if y.shape[1] < n:
        raise ValueError("too few auxiliary studies")
    plan = allocation(group, ref, n)
    for k in (1, 8, 64):
        # The fit receives only the revealed entries, including on the reference split.
        pair = [np.where(plan < k, row[:, :n], np.nan) for row in (ass, y)]
        args = [row[idx] for idx in (~ref, ref) for row in pair]
        save("k" + str(k), *design.from_observations(*args))
    (out / "manifest.json").write_text(
        json.dumps(stats, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("view", choices=["expanded", "clutter", "nonlinear"])
    p.add_argument("--data", type=Path, default=Path("lab/distributed/inputs"))
    p.add_argument("--trials", type=Path, default=Path("lab/chart_tasks/parallel.npz"))
    p.add_argument("--text", type=Path, default=Path("lab/raw_notes"))
    fit(p.parse_args())
